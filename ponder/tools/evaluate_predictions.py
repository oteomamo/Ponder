"""evaluate_predictions: score any tool's output against ground truth, missed hazards and false dispatches first.

One call handles four shapes of prediction:

    classification   a verdict or a score per row against a true/false (or multi-class) label
    ranking          an order (rank, or tier and score) against the rows that matter
    clustering       a predicted cluster id per row against the true incident
    numeric          an estimate per row against a measured value

Truth may sit in the predictions table or in a separate table joined on id. The join tries the
row id first and then other id columns, so the outputs of sibling tools score without extra
arguments: flagged readings keyed by a repeated entity, and claims that list their member reports
(each claim's verdict is then scored once per member, so a real hazard inside a dismissed claim
still counts as missed; in a ranking the claim keeps one place and matters when any member does).
Truth rows that no prediction covers are reported, never silently dropped. A truth row with a
start and end time holds only inside that window: a reading flagged outside it was a real reading.

Every numeric kernel (sorting, cumulative sums, scatter counts) runs on torch tensors placed by
`core.device`, so it runs on the GPU when one is present. Joining ids, reading class names and
factorising text columns is string work and stays on the CPU.

The `*_metrics` functions return unrounded floats so the tests can compare them with scikit-learn;
the tool rounds them for its compact result.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, cap, device, fit_summary, ok, require, resolve, roles, seconds, sig, snippet, tool

READ_ONLY = True

F64 = device.F64
MAX_CLASSES = 200
MAX_CODES = 20
ECE_BINS = 10
CUT_DIGITS = 6
_POW10 = [float(f"1e{e}") for e in range(-300, 301)]

LABEL_NAMES = ("is_true", "label", "truth", "correct", "actual", "target", "y_true", "ground_truth")
PRED_NAMES = ("verdict", "pred", "prediction", "predicted", "pred_label", "y_pred", "decision")
SCORE_NAMES = ("p", "score", "prob", "probability", "p_true")
VALUE_NAMES = ("estimate", "pred", "prediction", "predicted", "forecast", "yhat", "y_pred", "value", "reliability")
VALUE_LABEL_NAMES = ("actual", "target", "truth", "y_true", "ground_truth", "label", "value")
RANK_NAMES = ("rank", "position", "order", "priority_rank")
CLUSTER_NAMES = ("cluster_id", "cluster", "pred_cluster", "predicted_cluster", "group_id", "component")
TRUE_CLUSTER_NAMES = ("incident_id", "true_cluster", "truth_cluster")
RELEVANT_NAMES = ("life_safety", "is_true", "label", "relevant")
LO_NAMES, HI_NAMES = ("lo", "lower", "low"), ("hi", "upper", "high")

POSITIVE_WORDS = frozenset(
    {"true", "yes", "1", "real", "authentic", "correct", "confirmed", "probable", "auto_confirm", "verified_official",
     "verdadero", "cierto", "si", "sí", "supports", "consistent"}
)
NEGATIVE_WORDS = frozenset(
    {"false", "no", "0", "fake", "spoofed", "altered", "fabricated", "incorrect", "refuted", "unlikely", "auto_dismiss",
     "altered_from_official", "no_official_match", "falso", "refutes", "contradicted"}
)
ABSTAIN_WORDS = frozenset(
    {"unverified", "human_review", "unknown", "abstain", "matches_official_unverified_channel", "neutral", "inconclusive", "no_coverage",
     "stale", "unverified_treat_as_live", "unverified_life_safety_unknown"}
)
AUTH_WORDS = frozenset({"verified_official", "matches_official_unverified_channel", "altered_from_official", "no_official_match"})
DISPATCH_WORDS = frozenset({"confirmed", "probable", "unverified", "unlikely", "refuted", "auto_confirm", "human_review", "auto_dismiss"})
DISPATCH_SCORES = frozenset({"p"})
TELEMETRY_WORDS = frozenset({"spoofed", "real"})
FALSE_NOUNS = {"spoofed": "spoofed", "fabricated": "fabricated", "altered": "altered", "fake": "fakes"}
FLAG_NO = frozenset({"false", "no", "0", "falso"})
FLAG_YES = frozenset({"true", "yes", "1", "verdadero", "cierto", "si", "sí"})
EXACT_KEYS = frozenset({"best_threshold"})


def _is_num(s: pd.Series) -> bool:
    return (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)) and not pd.api.types.is_datetime64_any_dtype(s)


def _floats(s: pd.Series) -> np.ndarray:
    """A column as float64 with NaN for anything missing, unparseable or infinite."""
    try:
        out = np.array(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
    except (TypeError, ValueError):
        return np.full(len(s), np.nan)
    out[~np.isfinite(out)] = np.nan
    return out


def _only01(s: pd.Series) -> bool:
    values = _floats(s)
    return bool(np.isin(values[np.isfinite(values)], (0.0, 1.0)).all())


def _is_continuous(s: pd.Series) -> bool:
    """True for a numeric column that measures something (a score, an estimate) rather than coding a few classes."""
    if not _is_num(s) or pd.api.types.is_bool_dtype(s):
        return False
    values = _floats(s)
    finite = values[np.isfinite(values)]
    if (finite != np.floor(finite)).any():
        return True
    return len(np.unique(finite)) > MAX_CODES


def _find(df: pd.DataFrame, names: tuple[str, ...], *, numeric: bool = False, exclude: tuple[str, ...] = ()) -> str | None:
    lower = {str(c).lower(): str(c) for c in df.columns}
    for name in names:
        col = lower.get(name)
        if col is None or col in exclude or (numeric and not _is_num(df[col])):
            continue
        return col
    return None


def _key(value: Any) -> str:
    """A class value as a comparable word: True -> 'true', 1.0 -> '1', ' Confirmed ' -> 'confirmed'."""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return str(int(value)) if float(value).is_integer() else repr(float(value))
    return str(value).strip().lower()


def _pos_key(positive: Any) -> str | None:
    if positive is None:
        return None
    key = _key(positive)
    try:
        number = float(key)
        if number.is_integer():
            key = str(int(number))
    except ValueError:
        pass
    return key or None


def _polarity(pos_key: str | None) -> str:
    """'+' when the positive class means 'this is real', '-' when it means 'this is false', '?' otherwise."""
    if pos_key is None or pos_key in POSITIVE_WORDS:
        return "+"
    return "-" if pos_key in NEGATIVE_WORDS else "?"


def _classes(s: pd.Series, what: str, limit: int | None = MAX_CLASSES) -> tuple[np.ndarray, list[str]]:
    """Class code per row (-1 for missing) and the class words. CPU: hashing and normalising strings."""
    try:
        codes, uniques = pd.factorize(s, use_na_sentinel=True)
    except TypeError as exc:
        raise ToolFail(f"{what} holds values that are not labels", hint="Name a column of plain text, numbers or booleans.") from exc
    if limit is not None and len(uniques) > limit:
        raise ToolFail(
            f"{what} has {len(uniques):,} distinct values, too many to be classes",
            hint="For a numeric target set task='numeric'; for a score column set score_field=; to score one class against the rest set positive=.",
        )
    index: dict[str, int] = {}
    remap = np.full(len(uniques) + 1, -1, dtype=np.int64)
    for i, value in enumerate(uniques):
        key = _key(value)
        if key:
            remap[i] = index.setdefault(key, len(index))
    return remap[codes], list(index)


def _binarise(
    codes: np.ndarray, keys: list[str], pos_key: str | None, *, is_label: bool, col: str
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read class words as positive (1), negative (0) or undecided (NaN).

    Returns (value per row, abstain mask per row, words that could not be read).
    A value equal to `positive` is positive and every other value negative. When the column never
    holds `positive`, words are read by meaning instead: true-like against false-like.
    """
    lut = np.full(len(keys) + 1, np.nan)
    abstain = np.zeros(len(keys) + 1, dtype=bool)
    unknown: list[str] = []
    if pos_key is not None and pos_key in keys:
        for i, key in enumerate(keys):
            if key == pos_key:
                lut[i] = 1.0
            elif key in ABSTAIN_WORDS:
                abstain[i] = True
            else:
                lut[i] = 0.0
    elif _polarity(pos_key) != "?":
        flip = _polarity(pos_key) == "-"
        for i, key in enumerate(keys):
            if key in POSITIVE_WORDS:
                lut[i] = 0.0 if flip else 1.0
            elif key in NEGATIVE_WORDS:
                lut[i] = 1.0 if flip else 0.0
            elif key in ABSTAIN_WORDS:
                abstain[i] = True
            else:
                unknown.append(key)
    elif is_label:
        raise ToolFail(
            f"positive='{pos_key}' is not a value of '{col}'",
            hint=f"Set positive= to one of the values of '{col}': {keys[:12]}.",
        )
    else:
        for i, key in enumerate(keys):
            if key in ABSTAIN_WORDS:
                abstain[i] = True
            else:
                lut[i] = 0.0
    return lut[codes], abstain[codes], unknown


def _flag_values(s: pd.Series, what: str) -> tuple[np.ndarray, list[str]]:
    """A flag column as booleans, and the words that were neither true-like nor false-like.

    Missing and false-like values are False; everything else is True, so a hazard name or a code in a
    life-safety column is never read as 'no' on a guess. CPU: reading words.
    """
    codes, keys = _classes(s, what, None)
    lut = np.array([key not in FLAG_NO for key in keys] + [False])
    return lut[codes], [key for key in keys if key not in FLAG_NO and key not in FLAG_YES]


def _reading(col: str, keys: list[str], pos_key: str | None, *, is_label: bool) -> str:
    """One line saying how each word of a text column was read, so a wrong reading is visible to the caller."""
    value, _abstain, _unknown = _binarise(np.arange(len(keys)), keys, pos_key, is_label=is_label, col=col)
    groups = {
        "positive": [key for key, v in zip(keys, value) if v == 1.0],
        "negative": [key for key, v in zip(keys, value) if v == 0.0],
        "skipped" if is_label else "abstained": [key for key, v in zip(keys, value) if np.isnan(v)],
    }
    return f"'{col}' read as " + ", ".join(f"{name}={'|'.join(sorted(words)[:4])}" for name, words in groups.items() if words)


def _gain_kind(pcol: str | None, pkeys: list[str], scol: str | None) -> str:
    """'auth' for check_authenticity verdicts, 'dispatch' for verify_claims verdicts / actions / p or a triage tier,
    else 'neutral': the word the trust-everything gain is told in."""
    if pcol:
        words = set(pkeys)
        if words & AUTH_WORDS:
            return "auth"
        if (words and words <= DISPATCH_WORDS) or str(pcol).lower() == "tier":
            return "dispatch"
        return "neutral"
    return "dispatch" if scol and str(scol).lower() in DISPATCH_SCORES else "neutral"


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


def _num(x: Any) -> float | None:
    f = float(x)
    return f if math.isfinite(f) else None


def _rounded(d: dict[str, Any]) -> dict[str, Any]:
    """Drop missing values and round floats to four significant digits (whole numbers such as costs stay exact)."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, float):
            if v.is_integer() and abs(v) < 1e15:
                v = int(v)
            elif k not in EXACT_KEYS:
                v = sig(v, 4)
            if v is None:
                continue
        out[k] = v
    return out


def _count(k: Any, noun: str = "row") -> str:
    """'1 row', '2 rows', '0 false dispatches'."""
    if float(k) == 1:
        return f"1 {noun}"
    return f"{k:,} {noun}{'es' if noun.endswith(('ch', 'sh', 's', 'x')) else 's'}"


def _table(source: Any, what: str) -> pd.DataFrame:
    """core.resolve, plus inline JSON text of any length.

    CPU: parsing. resolve() tests a string as a file path before it tries JSON, which fails on JSON text longer
    than a file name may be, or holding a '/', so JSON text is parsed here first.
    """
    if isinstance(source, str) and source.lstrip()[:1] in ("[", "{"):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ToolFail(
                f"{what} looks like JSON but does not parse: {exc}",
                hint="Pass a handle, a file path, or a JSON list of records such as [{\"id\": \"r1\", \"p\": 0.9}].",
            ) from exc
        if isinstance(source, list) and not source:
            raise ToolFail(f"{what} has no records", hint="Pass at least one record.")
    return resolve(source, what=what)


def _fmt(x: Any, digits: int = 2) -> str:
    return "n/a" if x is None else f"{float(x):.{digits}f}"


def _summary(parts: list[str]) -> str:
    """The parts, most important first, as one line of at most 160 characters (core.fit_summary: whole clauses
    only, and '+N more' when some are left out)."""
    kept = [part for part in parts if part]
    return fit_summary(kept[0], kept[1:]) if kept else ""


def _nice_cut(lo: float, hi: float, digits: int = CUT_DIGITS) -> float | None:
    """The decimal with the fewest significant digits (at most `digits`) and lo < t <= hi, or None.

    Cutting at t flags exactly the rows that cutting at the score `hi` flags, and t survives the rounding of
    the JSON result unchanged. CPU: exact decimal arithmetic on two numbers.
    """
    if lo < 0.0 <= hi:
        return 0.0
    d = Decimal(repr(hi))
    lead = d.adjusted()
    for n in range(1, digits + 1):
        unit = Decimal(1).scaleb(lead - n + 1)
        t = float((d / unit).to_integral_value(rounding=ROUND_FLOOR) * unit)
        if lo < t <= hi:
            return t
    return None


def _above(top: float, digits: int = CUT_DIGITS) -> float:
    """A round number above every score that keeps at most `digits` significant digits: the cut that flags nothing."""
    t = float(math.floor(top) + 1)
    if abs(t) < 10**digits:
        return t
    d = Decimal(repr(top))
    unit = Decimal(1).scaleb(d.adjusted() - digits + 1)
    return float(((d / unit).to_integral_value(rounding=ROUND_FLOOR) + 1) * unit)


def _floor_sig(x: torch.Tensor, digits: int = CUT_DIGITS) -> torch.Tensor:
    """Each value rounded down to `digits` significant digits, on the device.

    The power of ten of each value comes from a table of exact powers and a bucket search, not from log10 or
    pow, so the CPU and the GPU agree to the last bit.
    """
    powers = device.tensor(_POW10)
    one, last = 300, len(_POW10) - 1
    lead = torch.clamp(torch.bucketize(x.abs(), powers, right=True) - 1, min=0, max=last) - one
    shift = digits - 1 - lead
    up = powers[torch.clamp(one + shift, min=one, max=last)]
    down = powers[torch.clamp(one - shift, min=one, max=last)]
    return torch.floor(x * up / down) * down / up


def confusion_cells(y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Cell per row for truth `y` in {0,1} and decision `d` in {0,1,NaN}: 0 tn, 1 fp, 2 abstained-negative, 3 fn, 4 tp, 5 abstained-positive."""
    decided = torch.where(torch.isnan(d), torch.full_like(d, 2.0), d)
    return (y * 3 + decided).long()


def decision_metrics(y: torch.Tensor, d: torch.Tensor) -> dict[str, Any]:
    """Confusion counts and precision, recall, f1, accuracy for truth `y` and decision `d` (NaN = abstained).

    Abstained rows are counted but left out of all four ratios.
    """
    tn, fp, a0, fn, tp, a1 = torch.bincount(confusion_cells(y, d), minlength=6).tolist()
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "abstained": a0 + a1, "abstained_positive": a1,
        "precision": _div(tp, tp + fp), "recall": _div(tp, tp + fn), "f1": _div(2 * tp, 2 * tp + fp + fn),
        "accuracy": _div(tp + tn, tp + fp + fn + tn),
    }


def score_metrics(
    y: torch.Tensor, s: torch.Tensor, threshold: float = 0.5, cost_fp: float = 1.0, cost_fn: float = 5.0, bins: int = ECE_BINS
) -> dict[str, float | None]:
    """Threshold-free quality and cost of a score `s` (higher = more likely positive) against binary `y`.

    One sort on the device, then cumulative true and false positives at each distinct score:
    auc (trapezoid over the ROC points, ties share a point), pr_auc (average precision), brier,
    ece (equal-width bins, right-closed as in scikit-learn's calibration_curve), the cost at
    `threshold`, and the cut that minimises cost_fp * FP + cost_fn * FN. Among equal-cost cuts the
    lowest wins, because it misses the fewest positives.

    best_threshold is a number of at most CUT_DIGITS significant digits, because that is what the JSON
    result carries: a cut between two scores closer than that is not offered, so calling again with
    threshold=best_threshold always reproduces cost_at_best. On scores with fewer digits (the usual
    case) this is the plain minimum over every distinct score.
    """
    n = y.numel()
    pos = y.sum()
    neg = n - pos
    ss, order = torch.sort(s, descending=True)
    yy = y[order]
    last = torch.ones(n, dtype=torch.bool, device=s.device)
    last[:-1] = ss[1:] != ss[:-1]
    seen = (torch.nonzero(last).squeeze(1) + 1).to(F64)
    tps = torch.cumsum(yy, 0)[last]
    fps = seen - tps
    cuts = ss[last]
    zero = torch.zeros(1, dtype=F64, device=s.device)
    tp0, fp0 = torch.cat([zero, tps]), torch.cat([zero, fps])
    auc = ((fp0[1:] - fp0[:-1]) * (tp0[1:] + tp0[:-1])).sum() / (2 * pos * neg)
    pr_auc = ((tps - tp0[:-1]) * tps / seen).sum() / pos

    flagged = (s >= threshold).to(F64)
    cost_at_threshold = cost_fp * ((1 - y) * flagged).sum() + cost_fn * (y * (1 - flagged)).sum()
    infinity = torch.full((1,), math.inf, dtype=F64, device=s.device)
    usable = _floor_sig(cuts) > torch.cat([cuts[1:], -infinity])
    every_cost = cost_fp * fps + cost_fn * (pos - tps)
    cost = torch.cat([(cost_fn * pos).reshape(1), torch.where(usable, every_cost, infinity)])
    lowest = cost.min()
    slack = 1e-9 * torch.clamp(lowest.abs(), min=1.0)
    best = torch.nonzero(cost <= lowest + slack).max()
    cost_at_best = cost[best]
    coarse = every_cost.min() < cost_at_best - torch.clamp(1e-3 * cost_at_best.abs(), min=slack)

    brier = ((s - y) ** 2).mean()
    edges = device.tensor(np.linspace(0.0, 1.0, bins + 1)[1:-1])
    which = torch.bucketize(s, edges, right=False)
    sum_p = torch.zeros(bins, dtype=F64, device=s.device).scatter_add_(0, which, s)
    sum_y = torch.zeros(bins, dtype=F64, device=s.device).scatter_add_(0, which, y)
    ece = (sum_p - sum_y).abs().sum() / n

    hi = cuts[torch.clamp(best - 1, min=0)]
    lo = cuts[torch.clamp(best, max=cuts.numel() - 1)]
    auc, pr_auc, cost_at_threshold, cost_at_best, best, hi, lo, brier, ece, top, bottom, pos, coarse = torch.stack(
        [auc, pr_auc, cost_at_threshold, cost_at_best, best.to(F64), hi, lo, brier, ece, ss[0], ss[-1], pos, coarse.to(F64)]
    ).tolist()
    best = int(best)
    inexact = False
    if best == 0:
        best_threshold = _above(top)
    else:
        nice = _nice_cut(lo if best < cuts.numel() else -math.inf, hi)
        inexact = nice is None
        best_threshold = hi if nice is None else nice
    probability = bottom >= 0.0 and top <= 1.0
    return {
        "auc": _num(auc),
        "pr_auc": _num(pr_auc),
        "brier": _num(brier) if probability else None,
        "ece": _num(ece) if probability else None,
        "cost_at_threshold": _num(cost_at_threshold),
        "best_threshold": best_threshold,
        "cost_at_best": _num(cost_at_best),
        "flags_nothing": best == 0 and pos > 0,
        "inexact_cut": inexact,
        "coarse_cut": bool(coarse),
    }


def multiclass_metrics(t: torch.Tensor, p: torch.Tensor, n_classes: int) -> tuple[dict[str, float | None], torch.Tensor]:
    """accuracy and macro F1 from a [classes, classes] confusion matrix built with one scatter count. Rows are truth."""
    conf = torch.bincount(t * n_classes + p, minlength=n_classes * n_classes).reshape(n_classes, n_classes).to(F64)
    hit = conf.diagonal()
    support = conf.sum(1) + conf.sum(0)
    present = support > 0
    f1 = torch.where(present, 2 * hit / torch.clamp(support, min=1.0), torch.zeros_like(hit))
    accuracy, macro_f1 = torch.stack([hit.sum() / conf.sum(), f1.sum() / present.sum()]).tolist()
    return {"accuracy": _num(accuracy), "macro_f1": _num(macro_f1), "classes": int(present.sum())}, conf


def rank_metrics(rel: torch.Tensor, keys: list[torch.Tensor], k: int) -> tuple[dict[str, float | None], torch.Tensor]:
    """Quality of an ordering against binary relevance `rel`.

    `keys` are sort keys, most significant first, each 'higher comes first'. Rows that tie on every
    key share their positions: every metric is its average over the possible orders of the tie, so
    the result does not depend on input row order. Without ties these are the usual precision@k,
    recall@k, nDCG@k (as scikit-learn's ndcg_score), mean position and first position (1 = top).
    Also returns each row's (average) position.
    """
    n = rel.numel()
    dev = rel.device
    perm = torch.arange(n, device=dev)
    for key in reversed(keys):
        perm = perm[torch.sort(key[perm], descending=True, stable=True).indices]
    new = torch.zeros(n, dtype=torch.bool, device=dev)
    new[0] = True
    for key in keys:
        ks = key[perm]
        new[1:] |= ks[1:] != ks[:-1]
    gid = torch.cumsum(new.long(), 0) - 1
    groups = int(gid[-1]) + 1
    size = torch.bincount(gid, minlength=groups).to(F64)
    start = torch.cumsum(size, 0) - size
    r = torch.zeros(groups, dtype=F64, device=dev).scatter_add_(0, gid, rel[perm])
    total = r.sum()
    kk = min(int(k), n)
    inside = torch.clamp(torch.clamp(start + size, max=kk) - start, min=0)
    hits = (r * inside / size).sum()
    discount = 1.0 / torch.log2(torch.arange(n, dtype=F64, device=dev) + 2.0)
    discount[kk:] = 0.0
    dcg = (r / size * torch.zeros(groups, dtype=F64, device=dev).scatter_add_(0, gid, discount)).sum()
    ideal = (discount * (torch.arange(n, device=dev) < total)).sum()
    centre = start + (size + 1) / 2
    has = r > 0
    first_g = torch.argmax(has.long())
    last_g = groups - 1 - torch.argmax(has.flip(0).long())
    first = start[first_g] + (size[first_g] + 1) / (r[first_g] + 1)
    last = start[last_g] + r[last_g] * (size[last_g] + 1) / (r[last_g] + 1)
    position = torch.empty(n, dtype=F64, device=dev)
    position[perm] = centre[gid]
    hits, dcg, ideal, mean, first, last, total, tied = torch.stack(
        [hits, dcg, ideal, (r * centre).sum(), first, last, total, (size > 1).sum().to(F64)]
    ).tolist()
    found = total > 0
    return {
        "k": kk,
        "relevant": int(total),
        "precision_at_k": hits / kk,
        "recall_at_k": hits / total if found else None,
        "ndcg_at_k": dcg / ideal if found else None,
        "mean_position": mean / total if found else None,
        "first_position": first if found else None,
        "last_position": last if found else None,
        "hits_at_k": hits,
        "tied_groups": int(tied),
    }, position


def cluster_metrics(c: torch.Tensor, t: torch.Tensor) -> tuple[dict[str, float | None], dict[str, torch.Tensor]]:
    """Pairwise and B-cubed precision, recall and F1 of predicted clusters `c` against true clusters `t` (int64 codes).

    Pair counts come from the sparse contingency table built with scatter-adds: no pair is ever
    enumerated. Also returns the per-row B-cubed terms and the table cells for breakdowns.
    """
    n = c.numel()
    dev = c.device
    kc, kt = int(c.max()) + 1, int(t.max()) + 1
    one = torch.ones(n, dtype=F64, device=dev)
    a = torch.zeros(kc, dtype=F64, device=dev).scatter_add_(0, c, one)
    b = torch.zeros(kt, dtype=F64, device=dev).scatter_add_(0, t, one)
    cell, inverse = torch.unique(c * kt + t, return_inverse=True)
    nij = torch.zeros(cell.numel(), dtype=F64, device=dev).scatter_add_(0, inverse, one)
    together = (nij * (nij - 1)).sum() / 2
    pred_pairs = (a * (a - 1)).sum() / 2
    true_pairs = (b * (b - 1)).sum() / 2
    item_p = nij[inverse] / a[c]
    item_r = nij[inverse] / b[t]
    together, pred_pairs, true_pairs, bp, br, n_pred, n_true = torch.stack(
        [together, pred_pairs, true_pairs, item_p.mean(), item_r.mean(), (a > 0).sum().to(F64), (b > 0).sum().to(F64)]
    ).tolist()
    return {
        "pair_precision": _div(together, pred_pairs),
        "pair_recall": _div(together, true_pairs),
        "pair_f1": _div(2 * together, pred_pairs + true_pairs),
        "bcubed_precision": bp,
        "bcubed_recall": br,
        "bcubed_f1": _div(2 * bp * br, bp + br),
        "clusters_pred": int(n_pred),
        "clusters_true": int(n_true),
        "pairs_pred": int(pred_pairs),
        "pairs_true": int(true_pairs),
        "pairs_both": int(together),
    }, {"item_p": item_p, "item_r": item_r, "nij": nij, "ci": torch.div(cell, kt, rounding_mode="floor"), "tj": cell % kt, "kc": kc, "kt": kt}


def numeric_metrics(x: torch.Tensor, y: torch.Tensor) -> dict[str, float | None]:
    """mae, rmse and bias (mean of prediction minus truth) plus the same for always predicting the mean truth."""
    err = x - y
    centred = y - y.mean()
    mae, rmse, bias, base_mae, base_rmse = torch.stack(
        [err.abs().mean(), torch.sqrt((err**2).mean()), err.mean(), centred.abs().mean(), torch.sqrt((centred**2).mean())]
    ).tolist()
    return {"mae": mae, "rmse": rmse, "bias": bias, "baseline_mae": base_mae, "baseline_rmse": base_rmse}


def _group_sums(g: torch.Tensor, n_groups: int, columns: list[torch.Tensor]) -> np.ndarray:
    """[groups, len(columns)] sums of each per-row column, by one scatter-add on the device."""
    mat = torch.stack([col.to(F64) for col in columns], dim=1)
    out = torch.zeros((n_groups, len(columns)), dtype=F64, device=g.device).index_add_(0, g, mat)
    return device.numpy(out)


@dataclass
class _Ctx:
    pred: pd.DataFrame
    truth: pd.DataFrame | None
    source: pd.DataFrame
    id_col: str | None = None
    used: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    unpredicted_life_safety: int = 0
    absent: pd.DataFrame | None = None
    truth_row: np.ndarray | None = None
    origin: np.ndarray | None = None
    expanded: tuple[int, int] | None = None
    _roles: Any = None

    @property
    def roles(self) -> Any:
        if self._roles is None:
            self._roles = roles(self.source)
        return self._roles

    def ids(self, rows: np.ndarray) -> list[str] | None:
        """Ids of the given prediction rows, for naming the misses (CPU: strings)."""
        col = self.id_col or self.roles.id
        if not col or not len(rows):
            return None
        return [snippet(v, 40) for v in self.pred[col].iloc[rows].tolist()]

    def truth_first(self, names: tuple[str, ...], **kw: Any) -> tuple[pd.DataFrame, str] | None:
        """A ground-truth column by default name: the truth table first, then predictions."""
        for df in ([self.truth, self.pred] if self.truth is not None else [self.pred]):
            col = _find(df, names, **kw)
            if col:
                return df, col
        return None

    def named(self, name: str, what: str, pred_first: bool = False) -> tuple[pd.DataFrame, str]:
        """A column the caller named, looked up in both tables."""
        frames = [self.pred] if self.truth is None else ([self.pred, self.truth] if pred_first else [self.truth, self.pred])
        for df in frames:
            if name in df.columns:
                return df, name
        merged = pd.DataFrame(columns=list(dict.fromkeys(str(c) for df in frames for c in df.columns)))
        require(merged, name, what)
        raise AssertionError("unreachable")

    def label(self, label_field: str | None) -> tuple[pd.DataFrame, str]:
        """The column holding the correct answer. With a separate truth table it must come from that table."""
        if label_field:
            return self.named(label_field, "label_field")
        df = self.truth if self.truth is not None else self.pred
        col = _find(df, LABEL_NAMES) or roles(df).label
        if not col:
            where = "truth" if self.truth is not None else "predictions"
            raise ToolFail(
                f"no ground-truth label column in {where}",
                hint=f"Set label_field= to the column holding the correct answer (default: is_true, else label). Columns in {where}: {list(map(str, df.columns))[:30]}",
            )
        return df, col

    def telemetry(self, df: pd.DataFrame) -> bool:
        """True when the `label` words on the label side are the telemetry labels spoofed | real, with a spoof among them.

        Looks at the rows being scored and at the truth rows left without a prediction (a detector may list no
        spoofed row at all). CPU: distinct words of one column.
        """
        col = _find(df, ("label",))
        if not col or _is_num(df[col]):
            return False
        parts = [df[col]] + ([self.absent[col]] if self.absent is not None and df is self.truth and col in self.absent.columns else [])
        try:
            words = {_key(v) for part in parts for v in pd.unique(part.dropna())}
        except TypeError:
            return False
        return "spoofed" in words and words <= TELEMETRY_WORDS

    def absent_positive(self, df: pd.DataFrame, col: str, pos_key: str | None) -> int:
        """How many truth rows without any prediction are positive in `col` (0 when the label is not from truth)."""
        if self.absent is None or df is not self.truth or col not in self.absent.columns:
            return 0
        codes, keys = _classes(self.absent[col], f"'{col}'", None)
        if pos_key is not None and pos_key not in keys and _polarity(pos_key) == "?":
            return 0
        value, _abstain, _unknown = _binarise(codes, keys, pos_key, is_label=True, col=col)
        return int((np.nan_to_num(value, nan=0.0) == 1.0).sum())

    def cluster_column(self) -> str | None:
        """The predicted-cluster column by default name. `claim_id` counts when it is not the row id: the member
        table of cluster_reports maps each report to its claim."""
        col = _find(self.pred, CLUSTER_NAMES)
        if col is None and "claim_id" in self.pred.columns and (self.id_col or self.roles.id) != "claim_id" and not self.pred["claim_id"].is_unique:
            col = "claim_id"
        return col

    def flag(self, name: str = "life_safety") -> np.ndarray | None:
        """A true/false column as a boolean array (missing = False), or None when there is no such column.

        A value that is neither true-like nor false-like (a hazard name, 'unknown', a code) counts as true:
        a life-safety flag is never read as 'no' on a guess.
        """
        hit = self.truth_first((name,))
        if not hit:
            return None
        df, col = hit
        flags, odd = _flag_values(df[col], f"'{col}'")
        if odd and name not in self.used:
            self.warnings.append(f"'{col}' holds values other than true/false ({', '.join(snippet(k, 20) for k in odd[:3])}): counted as {name.replace('_', ' ')}")
        self.used[name] = col
        return flags

    def outside_window(self) -> np.ndarray | None:
        """True for prediction rows timed outside the [start, end] window of the truth row they joined, else None.

        A truth row may say when its label holds (a sensor is spoofed from `start` to `end`); a reading flagged
        before or after that window was a real reading. Rows without a window or without a time are inside.
        """
        if self.truth is None or "start" not in self.truth.columns or "end" not in self.truth.columns:
            return None
        time_col = self.roles.time
        if not time_col or time_col not in self.pred.columns:
            return None
        columns = (self.truth["start"], self.truth["end"], self.pred[time_col])
        try:
            start, end, when = (seconds(s) for s in columns)
        except (ToolFail, TypeError, ValueError):
            return None
        if len({pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) for s in columns}) != 1:
            return None
        windowed = np.isfinite(start) & np.isfinite(end) & np.isfinite(when) & (start <= end)
        if not windowed.any():
            return None
        out = device.tensor(windowed, dtype=None) & ((device.tensor(when) < device.tensor(start)) | (device.tensor(when) > device.tensor(end)))
        self.used["window"] = f"start..end vs {time_col}"
        return device.numpy(out)

    def groups(self, group_field: str | None, keep: np.ndarray | None = None) -> tuple[torch.Tensor, list[Any]] | None:
        """Group code per kept row (on the device) and the group names. CPU: factorising the group column."""
        if not group_field:
            return None
        df, col = self.named(group_field, "group_field", pred_first=True)
        try:
            codes, uniques = pd.factorize(df[col], use_na_sentinel=True)
        except TypeError as exc:
            raise ToolFail(f"group_field '{col}' holds lists or objects, which cannot be grouped", hint="Name a column of plain text, numbers or booleans.") from exc
        names = list(uniques)
        if (codes < 0).any():
            codes = np.where(codes < 0, len(names), codes)
            names.append("(missing)")
        self.used["group"] = col
        return device.tensor(codes if keep is None else codes[keep], dtype=None), names


@dataclass
class _Out:
    summary: str
    n: int
    metrics: dict[str, Any] | None = None
    baseline: dict[str, Any] | None = None
    life_safety: dict[str, Any] | None = None
    by_group: list[dict[str, Any]] | None = None
    more: int = 0
    confusions: list[dict[str, Any]] | None = None
    hint: str | None = None


def _group_rows(names: list[Any], sizes: np.ndarray, top_k: int, row: Any) -> tuple[list[dict[str, Any]], int]:
    """The `top_k` largest groups (ties keep first-seen order), each formatted by `row(index)`."""
    order = np.argsort(-sizes, kind="stable")
    shown, more = cap(order[sizes[order] > 0], top_k)
    return [{"group": snippet(names[i], 40), "n": int(sizes[i]), **_rounded(row(i))} for i in shown.tolist()], more


def _text_key(s: pd.Series) -> pd.Series:
    s = s.reset_index(drop=True)
    if pd.api.types.is_float_dtype(s):
        values = s.to_numpy(dtype=np.float64, na_value=np.nan)
        finite = values[np.isfinite(values)]
        if len(finite) and (finite == np.floor(finite)).all():
            s = s.astype("Int64")
    elif s.dtype == object and pd.api.types.infer_dtype(s, skipna=True) not in ("string", "empty"):
        s = s.map(lambda v: int(v) if isinstance(v, (float, np.floating)) and math.isfinite(v) and float(v).is_integer() else v)
    missing = s.isna().to_numpy()
    out = s.astype(str).str.strip().astype(object)
    out[missing | (out == "").to_numpy()] = None
    return out


def _match(pred_ids: pd.Series, truth_ids: pd.Series) -> tuple[pd.Series, pd.Series, np.ndarray, np.ndarray]:
    """Keys of both id columns, the truth rows kept (first of each id) and, per prediction, its place among them (-1 = none)."""
    if pd.api.types.is_integer_dtype(pred_ids) and pd.api.types.is_integer_dtype(truth_ids):
        pk, tk = pred_ids.reset_index(drop=True), truth_ids.reset_index(drop=True)
    else:
        pk, tk = _text_key(pred_ids), _text_key(truth_ids)
    t_rows = np.flatnonzero(tk.notna().to_numpy() & ~tk.duplicated().to_numpy())
    loc = pd.Index(tk.iloc[t_rows]).get_indexer(pk)
    loc[pk.isna().to_numpy()] = -1
    return pk, tk, t_rows, loc


def _is_id_list(s: pd.Series) -> bool:
    """True when the column holds a list of ids per row (the member reports of a claim)."""
    return any(isinstance(v, (list, tuple, np.ndarray)) for v in s.head(50).tolist())


def _one_row_per_id(pred: pd.DataFrame, col: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Repeat each row once per id in its list, so one prediction about a group is scored against every member's truth.

    Also returns the original row of each repeated row. A row with an empty list is kept once with no id, so it
    is counted as unmatched instead of vanishing. CPU: the ids are Python lists.
    """
    lists = [(list(v) or [None]) if isinstance(v, (list, tuple, np.ndarray)) else [v] for v in pred[col].tolist()]
    origin = np.repeat(np.arange(len(pred)), [len(v) for v in lists])
    out = pred.iloc[origin].reset_index(drop=True)
    out[col] = pd.Series([x for v in lists for x in v], dtype=object)
    return out, origin


def _join(pred: pd.DataFrame, truth: pd.DataFrame, id_field: str | None, truth_id_field: str | None) -> tuple[_Ctx, dict[str, Any]]:
    """Align truth rows to prediction rows on id. Returns the joined view and {matched, unmatched, sample ids}."""
    found = roles(pred)
    if id_field:
        candidates = [require(pred, id_field, "id_field")]
    else:
        cols = [str(c) for c in pred.columns]
        named = [c for c in cols if c.lower() == "id" or c.lower().endswith("_id")]
        lists = [c for c in cols if c.lower().endswith("_ids") and _is_id_list(pred[c])]
        candidates = list(dict.fromkeys(([found.id] if found.id else []) + named + ([found.entity] if found.entity else []) + lists))[:8]
    if not candidates:
        raise ToolFail(
            "predictions have no id column to join to truth",
            hint=f"Set id_field= to the column holding the ids. Columns: {list(map(str, pred.columns))[:30]}",
        )
    best: tuple[int, str, str, Any] | None = None
    for pid in candidates:
        if truth_id_field:
            tid = require(truth, truth_id_field, "truth_id_field")
        else:
            tid = _find(truth, ("id",)) or (pid if pid in truth.columns else None) or roles(truth).id
        if not tid:
            raise ToolFail(
                "truth has no id column to join on",
                hint=f"Set truth_id_field= to the column holding the ids. Truth columns: {list(map(str, truth.columns))[:30]}",
            )
        frame, origin = _one_row_per_id(pred, pid) if _is_id_list(pred[pid]) else (pred, None)
        matchup = _match(frame[pid], truth[tid])
        hits = int((matchup[3] >= 0).sum())
        if best is None or hits > best[0]:
            best = (hits, pid, tid, matchup, frame, origin)
        if hits and pid == found.id:
            break
    assert best is not None
    _hits, pid, tid, (pk, tk, t_rows, loc), frame, origin = best

    ctx = _Ctx(pred=frame, truth=None, source=frame, id_col=pid, _roles=found)
    ctx.used.update(id=pid, truth_id=tid)
    if origin is not None:
        ctx.expanded = (len(pred), len(frame))
    pred = frame
    t_ok = tk.notna().to_numpy()
    duplicates = int(t_ok.sum()) - len(t_rows)
    if duplicates:
        ctx.warnings.append(f"{_count(duplicates, 'duplicate id')} in truth: first row kept")
    if pid != found.id:
        repeated = int(pk.dropna().duplicated().sum())
        if repeated:
            ctx.warnings.append(f"{_count(repeated, 'repeated id')} in predictions: each row scored")
    hit = loc >= 0
    seen = np.zeros(len(t_rows), dtype=bool)
    seen[loc[hit]] = True
    left_over = t_rows[~seen]
    table = _find(truth, ("table",))
    if table and hit.any() and len(left_over):
        covered = set(truth[table].iloc[t_rows[seen]].dropna().unique())
        left_over = left_over[truth[table].iloc[left_over].isin(covered).to_numpy()]
    life = _find(truth, ("life_safety",))
    if life and len(left_over):
        ctx.unpredicted_life_safety = int(_flag_values(truth[life].iloc[left_over], f"'{life}'")[0].sum())
    if len(left_over):
        ctx.absent = truth.iloc[left_over]
    theirs = f"'{snippet(tk.dropna().iloc[0], 30)}'" if t_ok.any() else "(none)"
    if table and t_ok.any():
        rows = np.flatnonzero(t_ok)
        tables = truth[table].iloc[rows].astype(str).to_numpy()
        firsts = np.sort(np.unique(tables, return_index=True)[1])[:4]
        theirs = ", ".join(f"'{snippet(tk.iloc[rows[i]], 30)}' ({snippet(tables[i], 20)})" for i in firsts)
    info = {
        "matched": int(hit.sum()),
        "unmatched": {"predictions": int((~hit).sum()), "truth": int(len(left_over))},
        "sample": (snippet(pk.dropna().iloc[0], 30) if pk.notna().any() else None, theirs),
    }
    ctx.pred = (pred if hit.all() else pred.iloc[np.flatnonzero(hit)]).reset_index(drop=True)
    ctx.truth_row = t_rows[loc[hit]]
    ctx.truth = truth.iloc[ctx.truth_row].reset_index(drop=True)
    if origin is not None:
        ctx.origin = origin[hit]
    return ctx, info


def _pick_task(ctx: _Ctx, a: dict[str, Any]) -> str:
    """Choose the evaluation from the columns present (explicit fields win)."""
    pred = ctx.pred
    if a["cluster_field"] or a["truth_cluster_field"]:
        return "clustering"
    label_side = ctx.truth if ctx.truth is not None else pred
    label_col = a["label_field"] or _find(label_side, LABEL_NAMES)
    has_verdict = bool(a["pred_field"]) or _find(pred, PRED_NAMES) is not None
    score_col = a["score_field"] or _find(pred, SCORE_NAMES, numeric=True, exclude=(label_col,) if label_col else ())
    queued = _find(pred, RANK_NAMES, numeric=True) is not None or str(a["score_field"] or "").lower() in RANK_NAMES
    ranked = queued or _find(pred, ("tier",), numeric=True) is not None
    relevance = a["label_field"] or ctx.truth_first(RELEVANT_NAMES)
    truth_marks_life = ctx.truth is not None and _find(ctx.truth, ("life_safety",)) is not None
    if queued and relevance and not a["pred_field"] and (not has_verdict or truth_marks_life):
        return "ranking"
    if not has_verdict:
        if ranked and relevance:
            return "ranking"
        if a["positive"] is None and not a["label_field"] and not a["score_field"]:
            cluster = ctx.cluster_column() if _find(pred, CLUSTER_NAMES) or not score_col else None
            if cluster and ctx.truth_first(TRUE_CLUSTER_NAMES, exclude=(cluster,)):
                return "clustering"
    if label_col:
        df, col = ctx.named(label_col, "label_field") if a["label_field"] else (label_side, label_col)
        measured = _is_num(df[col]) and not pd.api.types.is_bool_dtype(df[col]) and not _only01(df[col])
        worded = _find(pred, PRED_NAMES)
        if measured and a["positive"] is None and not a["pred_field"] and not (worded and not _is_num(pred[worded])):
            return "numeric"
        return "classification"
    if relevance and score_col:
        return "ranking"
    if ctx.truth_first(VALUE_LABEL_NAMES, numeric=True) and _find(pred, VALUE_NAMES + SCORE_NAMES, numeric=True):
        return "numeric"
    raise ToolFail(
        "cannot tell what to evaluate from the columns present",
        hint="Need a ground-truth column (is_true, label, life_safety or incident_id) in truth or predictions. "
        f"Or set task= and the matching *_field arguments. Prediction columns: {list(map(str, pred.columns))[:30]}",
    )


def _classification(ctx: _Ctx, a: dict[str, Any]) -> _Out:
    pred = ctx.pred
    lab_df, lab_col = ctx.label(a["label_field"])
    same = lab_df is pred
    pos_key = _pos_key(a["positive"])
    if pos_key is None and ctx.telemetry(lab_df):
        pos_key = "spoofed"
        ctx.assumptions.append("truth labels are spoofed|real, so positive defaults to 'spoofed' (what a detector looks for); set positive='real' to score the other way")
    polarity = _polarity(pos_key)
    threshold, cost_fp, cost_fn, top_k = float(a["threshold"]), float(a["cost_fp"]), float(a["cost_fn"]), int(a["top_k"])

    taken = (lab_col,) if same else ()
    pcol = require(pred, a["pred_field"], "pred_field") if a["pred_field"] else _find(pred, PRED_NAMES if same else PRED_NAMES + ("label",), exclude=taken)
    scol = require(pred, a["score_field"], "score_field") if a["score_field"] else None
    if scol and not _is_num(pred[scol]) and not np.isfinite(_floats(pred[scol])).any():
        raise ToolFail(f"score_field '{scol}' is not numeric", hint="Name a numeric score column, or pass a verdict column as pred_field.")
    if pcol and _is_continuous(pred[pcol]):
        if scol and scol != pcol:
            raise ToolFail(
                f"pred_field '{pcol}' holds numbers, not labels",
                hint=f"Pass '{pcol}' as score_field=, or name a column of predicted labels (e.g. 'verdict') as pred_field=.",
            )
        scol, pcol = pcol, None
    elif pcol and pcol == scol:
        pcol = None
    if scol is None:
        scol = _find(pred, SCORE_NAMES, numeric=True, exclude=taken + ((pcol,) if pcol else ()))
    if not pcol and not scol:
        raise ToolFail(
            "predictions have no verdict or score column",
            hint=f"Set pred_field= (predicted label, e.g. 'verdict') or score_field= (numeric, e.g. 'p'). Columns: {list(map(str, pred.columns))[:30]}",
        )
    ctx.used["label"] = lab_col

    limit = None if pos_key is not None else MAX_CLASSES
    codes, keys = _classes(lab_df[lab_col], f"label_field '{lab_col}'", limit)
    pcodes, pkeys = _classes(pred[pcol], f"pred_field '{pcol}'", limit) if pcol else (None, [])
    label_key = pos_key
    if pos_key is not None and pos_key not in keys and polarity == "?":
        if pos_key not in pkeys:
            raise ToolFail(
                f"positive='{pos_key}' is not a value of '{lab_col}'" + (f" or '{pcol}'" if pcol else ""),
                hint=f"Set positive= to one of the values of '{lab_col}': {keys[:12]}" + (f", or of '{pcol}': {pkeys[:12]}." if pcol else "."),
            )
        label_key, polarity = None, "+"
        ctx.assumptions.append(f"'{lab_col}' has no value '{pos_key}': its true-like values are taken as positive")
    y, _label_abstain, unknown = _binarise(codes, keys, label_key, is_label=True, col=lab_col)
    if unknown and pos_key is not None:
        raise ToolFail(
            f"positive='{pos_key}' is not a value of '{lab_col}', whose values {unknown[:6]} cannot be read as true or false",
            hint=f"Set positive= to one of the values of '{lab_col}': {keys[:12]}.",
        )
    if unknown or (pos_key is None and len(keys) > 2 and set(pkeys) & set(keys)):
        return _multiclass(ctx, a, codes, keys, lab_col, pcol)
    if not _is_num(lab_df[lab_col]) and set(keys) - {"true", "false"}:
        ctx.assumptions.append(_reading(lab_col, keys, label_key, is_label=True))

    y_row = y
    outside = ctx.outside_window() if polarity != "?" and lab_df is ctx.truth else None
    if outside is not None:
        genuine = 0.0 if polarity == "-" else 1.0
        moved = outside & ~np.isnan(y) & (y != genuine)
        if moved.any():
            y = np.where(moved, genuine, y)
            ctx.assumptions.append(f"{_count(int(moved.sum()))} timed outside the truth row's start-end window scored as real")

    labelled = ~np.isnan(y)
    skipped = int((~labelled).sum())
    if skipped:
        ctx.warnings.append(f"{_count(skipped)} skipped: no usable label in '{lab_col}'")
    n = int(labelled.sum())
    if n == 0:
        return _Out(f"no rows with a label in '{lab_col}' to score", 0, hint="Check label_field: every value is missing.")

    score = _floats(pred[scol]) if scol else None
    yt = device.tensor(y[labelled])
    st = device.tensor(score[labelled]) if scol else None
    if scol:
        ctx.used["score"] = scol
    if pcol:
        d, p_abstain, p_unknown = _binarise(pcodes, pkeys, pos_key, is_label=False, col=pcol)
        if p_unknown and len(p_unknown) == len(pkeys):
            raise ToolFail(
                f"cannot read the values of '{pcol}' as predictions: {pkeys[:8]}",
                hint="Set positive= to the value that means positive, or pred_field= / score_field= to another column. "
                f"Words understood: {sorted(POSITIVE_WORDS | NEGATIVE_WORDS | ABSTAIN_WORDS)}",
            )
        if p_unknown:
            ctx.warnings.append(f"unrecognised values {p_unknown[:4]} in '{pcol}' counted as abstained; set positive= to map them")
        blank = int((pcodes[labelled] < 0).sum())
        if blank:
            ctx.warnings.append(f"{_count(blank)} counted as abstained: no prediction in '{pcol}'")
        ctx.used["pred"] = pcol
        if not _is_num(pred[pcol]):
            ctx.assumptions.append(_reading(pcol, pkeys, pos_key, is_label=False))
        dt = device.tensor(d[labelled])
    else:
        dt = torch.where(torch.isnan(st), st, (st >= threshold).to(F64))
        ctx.used["decision"] = f"{scol}>={threshold:g}"
        blank = int(torch.isnan(st).sum())
        if blank:
            ctx.warnings.append(f"{_count(blank)} counted as abstained: no score in '{scol}'")

    metrics = decision_metrics(yt, dt)
    tp, fp, fn, tn, abstained = (metrics[key] for key in ("tp", "fp", "fn", "tn", "abstained"))
    a1 = metrics.pop("abstained_positive")
    n_pos = tp + fn + a1
    n_neg = n - n_pos
    metrics["abstained"] = abstained or None
    metrics["recall_all"] = _div(tp, n_pos)
    metrics["f1_all"] = _div(2 * tp, 2 * tp + fp + fn + a1)
    metrics["decided"] = (n - abstained) / n
    if abstained:
        metrics["abstained_positive"] = a1 or None
    if pcol:
        metrics["cost"] = cost_fp * fp + cost_fn * fn
    absent = ctx.absent_positive(lab_df, lab_col, label_key)
    n_caught = n_truth_pos = 0
    if lab_df is ctx.truth:
        where = device.tensor(ctx.truth_row[labelled], dtype=None)
        size = int(ctx.truth_row.max()) + 1
        marks = torch.stack([device.tensor(np.nan_to_num(y_row[labelled], nan=0.0)), yt, yt * (dt == 1)], dim=1)
        per_row = torch.zeros((size, 3), dtype=F64, device=yt.device).scatter_reduce_(0, where[:, None].expand(-1, 3), marks, reduce="amax", include_self=True)
        n_labelled_pos, n_present, n_caught = (int(v) for v in per_row.sum(0).tolist())
        absent += max(0, n_labelled_pos - n_present)
        n_truth_pos = n_present + absent
        if n_truth_pos:
            metrics["recall_truth_rows"] = _div(n_caught, n_truth_pos)
        if absent:
            metrics["absent_positive"] = absent
            metrics["recall_with_absent"] = _div(n_caught, n_truth_pos)
            gone = "absent from predictions" + (" or listed only outside their time window" if y is not y_row else "")
            ctx.warnings.append(
                f"{_count(absent, 'positive truth row')} {gone}: if the tool lists only what it flags they are misses, "
                f"and recall over all {n_truth_pos:,} positive truth rows is {_fmt(metrics['recall_with_absent'])}"
            )
    flagged_only = n_truth_pos > 0 and fn == 0 and tn == 0 and not abstained

    hint = None
    upside_down = ""
    if scol:
        scored = ~torch.isnan(st)
        unscored = int((~scored).sum())
        if unscored and pcol:
            ctx.warnings.append(f"{_count(unscored)} left out of auc, brier, ece and the threshold search: no score in '{scol}'")
        if unscored < n:
            sm = score_metrics(yt[scored], st[scored], threshold, cost_fp, cost_fn)
            flags_nothing, inexact_cut, coarse_cut = sm.pop("flags_nothing"), sm.pop("inexact_cut"), sm.pop("coarse_cut")
            metrics.update(sm)
            note = f"cost_fp={cost_fp:g} and cost_fn={cost_fn:g} set best_threshold and the costs"
            if pcol and abstained:
                note += f"; cost covers the {n - abstained:,} decided rows only, cost_at_threshold and cost_at_best every scored row"
            ctx.assumptions.append(note)
            if sm["auc"] is None:
                ctx.warnings.append("auc and pr_auc need both classes in truth")
            elif sm["auc"] < 0.4:
                ctx.warnings.append(f"auc below 0.5: '{scol}' ranks positives lower than negatives")
                if pos_key is None:
                    hint = f"If a high '{scol}' means false or spoofed rather than true, set positive='false'."
                else:
                    hint = f"A high '{scol}' must mean positive='{pos_key}': pass a score_field that does, or change positive=."
                if not pcol:
                    upside_down = f"CHECK positive=: '{snippet(scol, 20)}' ranks positives below negatives (auc {_fmt(sm['auc'])})"
            if sm["brier"] is None:
                ctx.warnings.append(f"'{scol}' is not within 0-1: brier and ece skipped")
            if flags_nothing:
                ctx.warnings.append("best_threshold is above every score: at these costs flagging nothing is cheapest")
            if inexact_cut:
                ctx.warnings.append(f"best_threshold needs more than {CUT_DIGITS} significant digits: pass it unrounded")
            if coarse_cut:
                ctx.warnings.append(f"some scores differ only beyond {CUT_DIGITS} significant digits: best_threshold is the cheapest cut a threshold of that precision can make")

    if polarity == "-":
        base = {"name": "trust_everything", "tp": 0, "fp": 0, "fn": n_pos, "tn": n_neg, "recall": _div(0, n_pos), "accuracy": _div(n_neg, n),
                "cost": cost_fn * n_pos, "falsehoods_caught": tp}
    else:
        base = {"name": "trust_everything" if polarity == "+" else "all_positive", "tp": n_pos, "fp": n_neg, "fn": 0, "tn": 0,
                "precision": _div(n_pos, n), "recall": _div(n_pos, n_pos), "f1": _div(2 * n_pos, 2 * n_pos + n_neg), "accuracy": _div(n_pos, n),
                "cost": cost_fp * n_neg, "false_dispatches_avoided" if polarity == "+" else "false_positives_avoided": tn}

    life = None
    life_text = ""
    flags = ctx.flag("life_safety")
    if flags is not None:
        unlabelled = int((flags & ~labelled).sum())
        if unlabelled:
            ctx.warnings.append(f"{_count(unlabelled, 'life-safety row')} not in the life_safety line: no usable label in '{lab_col}'")
        lt = device.tensor(flags[labelled], dtype=None)
        undecided = torch.isnan(dt)
        called_real, is_real = (0, 0) if polarity == "-" else (1, 1)
        real = lt & (yt == is_real)
        missed = real & ~(dt == called_real)
        n_real, n_missed, n_wait = torch.stack([real.sum(), missed.sum(), (real & undecided).sum()]).tolist()
        rows = np.flatnonzero(labelled)[device.numpy(torch.nonzero(missed).squeeze(1)[:top_k])]
        life = {"n": n_real, "missed": n_missed, "abstained": n_wait or None, "recall": _div(n_real - n_missed, n_real),
                "missed_ids": ctx.ids(rows), "unpredicted": ctx.unpredicted_life_safety or None}
        waiting = f" ({n_wait:,} abstained)" if n_wait else ""
        life_text = f"life safety {n_missed:,} of {n_real:,} missed{waiting}" if n_real else ""

    by_group, more = None, 0
    grouped = ctx.groups(a["group_field"], labelled)
    if grouped:
        g, names = grouped
        table = device.numpy(torch.bincount(g * 6 + confusion_cells(yt, dt), minlength=len(names) * 6).reshape(len(names), 6))
        by_group, more = _group_rows(
            names, table.sum(1), top_k,
            lambda i: {"recall": _div(table[i, 4], table[i, 4] + table[i, 3]), "precision": _div(table[i, 4], table[i, 4] + table[i, 1]),
                       "fn": int(table[i, 3]), "fp": int(table[i, 1])},
        )

    if polarity == "-" and flagged_only:
        gain = f"{_count(fp, 'false alarm')} among {_count(n, 'flagged row')}"
    elif polarity == "-":
        gain = f"{tp:,} of {n_pos:,} {FALSE_NOUNS.get(pos_key or '', 'falsehoods')} caught, {_count(fp, 'false alarm')}"
    elif polarity == "+":
        kind = _gain_kind(pcol, pkeys, scol)
        if kind == "auth":
            gain = f"{_count(tn, 'fake')} not trusted vs trust-everything"
        elif kind == "dispatch":
            gain = f"{_count(tn, 'false dispatch')} avoided vs trust-everything"
        else:
            gain = f"{_count(tn, 'false item')} not acted on vs trust-everything"
    else:
        gain = f"{_count(tn, 'false positive')} avoided vs all-positive"
    absent_text = (f"{_fmt(metrics['recall_with_absent'])} if the {_count(absent, 'absent positive')} {'is a miss' if absent == 1 else 'are misses'}"
                   if absent else "")
    if flagged_only:
        recall_text = f"recall {_fmt(n_caught / n_truth_pos)} ({n_caught:,} of {_count(n_truth_pos, 'positive truth row')} caught)"
    elif a1:
        noun = "true" if polarity == "+" else (pos_key if polarity == "-" and pos_key in FALSE_NOUNS else "false" if polarity == "-" else "positive")
        recall_text = (f"recall {_fmt(metrics['recall_all'])} of all {noun} ({tp:,} of {n_pos:,}; {a1:,} undecided)"
                       f"{'; ' + absent_text if absent else ''}, {_fmt(metrics['recall'])} of decided")
    elif absent:
        recall_text = f"recall {_fmt(metrics['recall'])} on rows listed ({absent_text})"
    else:
        recall_text = f"recall {_fmt(metrics['recall'])}"
    if abstained:
        every = "true" if polarity == "+" else "positive"
        ctx.assumptions.append(f"recall, f1, accuracy: decided rows only; recall_all, f1_all: every {every} row, abstained counted as not found")
    parts = [upside_down, f"{recall_text}, precision {_fmt(metrics['precision'])}", life_text, gain,
             f"{abstained:,} abstained" if abstained else "", f"auc {_fmt(metrics.get('auc'))}" if metrics.get("auc") is not None else "", f"n {n:,}"]
    return _Out(_summary(parts), n, _rounded(metrics), _rounded(base), _rounded(life) if life else None, by_group, more, hint=hint)


def _multiclass(ctx: _Ctx, a: dict[str, Any], codes: np.ndarray, keys: list[str], lab_col: str, pcol: str | None) -> _Out:
    """More than two classes (or two that are not true/false words): accuracy, macro F1 and the top confusions."""
    top_k = int(a["top_k"])
    if not pcol:
        raise ToolFail(
            f"'{lab_col}' has classes {keys[:8]}, which a score cannot be compared with",
            hint="Set positive= to one of those classes to score it against the rest, or pred_field= to a predicted-class column.",
        )
    pred = ctx.pred
    pcodes, pkeys = _classes(pred[pcol], f"pred_field '{pcol}'")
    classes = list(keys)
    index = {key: i for i, key in enumerate(classes)}
    remap = np.full(len(pkeys) + 1, -1, dtype=np.int64)
    for i, key in enumerate(pkeys):
        if key in ABSTAIN_WORDS and key not in index:
            continue
        remap[i] = index.setdefault(key, len(classes))
        if remap[i] == len(classes):
            classes.append(key)
    p = remap[pcodes]
    labelled = codes >= 0
    skipped = int((~labelled).sum())
    if skipped:
        ctx.warnings.append(f"{_count(skipped)} skipped: no label in '{lab_col}'")
    decided = labelled & (p >= 0)
    abstained = int((labelled & (p < 0)).sum())
    n = int(labelled.sum())
    ctx.used.update(label=lab_col, pred=pcol)
    if not decided.any():
        return _Out(f"no rows with both a label and a prediction to score ({abstained} abstained)", n, hint="Check pred_field and label_field.")
    k = len(classes)
    tt, pt = device.tensor(codes[decided], dtype=None), device.tensor(p[decided], dtype=None)
    scores, conf = multiclass_metrics(tt, pt, k)
    table = device.numpy(conf)
    wrong = table.copy()
    np.fill_diagonal(wrong, 0)
    flat = wrong.ravel()
    confusions = [
        {"true": snippet(classes[i // k], 30), "pred": snippet(classes[i % k], 30), "n": int(flat[i])}
        for i in np.argsort(-flat, kind="stable")[:top_k].tolist()
        if flat[i] > 0
    ]
    truth_sizes = table.sum(1)
    major = int(np.argmax(truth_sizes))
    metrics = {**scores, "abstained": abstained or None, "confusion_pairs": int((wrong > 0).sum())}
    base = {"name": "majority_class", "class": snippet(classes[major], 30), "accuracy": float(truth_sizes[major] / table.sum())}

    life = None
    flags = ctx.flag("life_safety")
    if flags is not None:
        lt = device.tensor(flags[labelled], dtype=None)
        right = device.tensor((codes == p)[labelled], dtype=None)
        n_life, n_wrong = torch.stack([lt.sum(), (lt & ~right).sum()]).tolist()
        rows = np.flatnonzero(labelled)[device.numpy(torch.nonzero(lt & ~right).squeeze(1)[:top_k])]
        life = {"n": n_life, "wrong": n_wrong, "wrong_ids": ctx.ids(rows), "unpredicted": ctx.unpredicted_life_safety or None}

    by_group, more = None, 0
    grouped = ctx.groups(a["group_field"], decided)
    if grouped:
        g, names = grouped
        sums = _group_sums(g, len(names), [torch.ones_like(tt), tt == pt])
        by_group, more = _group_rows(names, sums[:, 0], top_k, lambda i: {"accuracy": _div(sums[i, 1], sums[i, 0])})

    worst = f"most confused: {confusions[0]['true']} called {confusions[0]['pred']} x{confusions[0]['n']}" if confusions else "no confusions"
    parts = [f"accuracy {_fmt(scores['accuracy'])}, macro F1 {_fmt(scores['macro_f1'])} over {scores['classes']} classes", worst,
             f"life safety {life['wrong']} of {life['n']} wrong" if life else "", f"{abstained} abstained" if abstained else "", f"n {n:,}"]
    return _Out(_summary(parts), n, _rounded(metrics), _rounded(base), _rounded(life) if life else None, by_group, more, confusions or None,
                hint="Set positive=<class> for precision and recall of one class against the rest.")


def _ranking(ctx: _Ctx, a: dict[str, Any]) -> _Out:
    pred = ctx.pred
    k, top_k = int(a["k"]), int(a["top_k"])
    if a["label_field"]:
        rel_df, rel_col = ctx.named(a["label_field"], "label_field")
    else:
        hit = ctx.truth_first(RELEVANT_NAMES)
        if not hit:
            raise ToolFail(
                "no column marks which items matter",
                hint=f"Set label_field= to a true/false column in truth or predictions (default: life_safety, else is_true). Columns: {list(map(str, (ctx.truth if ctx.truth is not None else pred).columns))[:30]}",
            )
        rel_df, rel_col = hit
    codes, keys = _classes(rel_df[rel_col], f"label_field '{rel_col}'")
    value, _abstain, unknown = _binarise(codes, keys, _pos_key(a["positive"]), is_label=True, col=rel_col)
    if unknown:
        raise ToolFail(
            f"cannot tell which values of '{rel_col}' mark the items that matter: {keys[:8]}",
            hint="Set positive= to the value that marks them, or label_field= to a true/false column.",
        )
    blank = int(np.isnan(value).sum())
    if blank:
        ctx.warnings.append(f"{_count(blank)} ranked but counted as not mattering: no value in '{rel_col}'")
    rel = np.nan_to_num(value, nan=0.0)
    ctx.used["label"] = rel_col
    if rel_df is pred and not a["label_field"] and rel_col.lower() == "life_safety":
        ctx.assumptions.append(f"'{rel_col}' comes from the predictions table itself and is taken as ground truth; pass truth= to score against labelled data")

    exclude = (rel_col,) if rel_df is pred else ()
    columns: list[tuple[str, bool]] = []
    if a["score_field"]:
        col = require(pred, a["score_field"], "score_field")
        columns.append((col, col.lower() in RANK_NAMES))
    else:
        rank_col = _find(pred, RANK_NAMES, numeric=True, exclude=exclude)
        score_col = _find(pred, SCORE_NAMES + ("priority",), numeric=True, exclude=exclude)
        tier_col = _find(pred, ("tier",), numeric=True, exclude=exclude)
        if rank_col:
            columns.append((rank_col, True))
        else:
            if tier_col:
                columns.append((tier_col, True))
            if score_col:
                columns.append((score_col, False))
    if not columns:
        raise ToolFail(
            "predictions have no rank or score column to order by",
            hint=f"Set score_field= to a numeric column (higher = earlier; a column named rank counts 1 as first). Columns: {list(map(str, pred.columns))[:30]}",
        )
    for col, _asc in columns:
        if not _is_num(pred[col]):
            raise ToolFail(f"'{col}' is not numeric, so it cannot order the rows", hint="Set score_field= to a numeric rank or score column.")
    ctx.used["order"] = ", ".join(f"{col} {'asc' if asc else 'desc'}" for col, asc in columns)

    first = None
    if ctx.origin is not None:
        _rows, item = torch.unique_consecutive(device.tensor(ctx.origin, dtype=None), return_inverse=True)
        starts = torch.ones_like(item, dtype=torch.bool)
        starts[1:] = item[1:] != item[:-1]
        first = device.numpy(torch.nonzero(starts).squeeze(1))
        pred = pred.iloc[first]

    def per_item(x: np.ndarray) -> torch.Tensor:
        t = device.tensor(np.asarray(x, dtype=np.float64))
        if first is None:
            return t
        return torch.zeros(len(first), dtype=F64, device=t.device).scatter_reduce_(0, item, t, reduce="amax", include_self=True)

    n = len(pred)
    keys_t = []
    unranked = np.zeros(n, dtype=bool)
    for col, asc in columns:
        values = _floats(pred[col])
        unranked |= np.isnan(values)
        keys_t.append(device.tensor(np.where(np.isnan(values), -np.inf, -values if asc else values)))
    if unranked.any():
        ctx.warnings.append(f"{_count(int(unranked.sum()))} placed last: no rank or score")
    rt = per_item(rel)
    scores, position = rank_metrics(rt, keys_t, k)
    kk = scores["k"]
    if scores["tied_groups"]:
        ctx.warnings.append(f"{_count(scores['tied_groups'], 'tied group')} in the order: metrics are averaged over tie orders")
    keep = ("k", "relevant", "precision_at_k", "recall_at_k", "ndcg_at_k", "mean_position", "first_position")
    metrics = {key: scores[key] for key in keep}
    absent = ctx.absent_positive(rel_df, rel_col, _pos_key(a["positive"]))
    if absent:
        metrics["absent_relevant"] = absent
        ctx.warnings.append(f"{_count(absent)} that matter are absent from the ranking: never reached, and not in recall")

    time_col = ctx.roles.time
    if time_col and time_col in pred.columns:
        when = seconds(pred[time_col])
        late = int(np.isnan(when).sum())
        if late:
            ctx.warnings.append(f"{_count(late)} last in the first-in-first-out baseline: no time")
        fifo, _pos = rank_metrics(rt, [device.tensor(np.where(np.isnan(when), -np.inf, -when))], k)
        base = {"name": "fifo", **{key: fifo[key] for key in keep[2:]}}
        ctx.used["time"] = time_col
        base_name = "FIFO"
    else:
        chance, _pos = rank_metrics(rt, [torch.zeros_like(rt)], k)
        base = {"name": "random_order", **{key: chance[key] for key in keep[2:]}}
        base_name = "random"

    life = None
    flags = ctx.flag("life_safety")
    own = flags is not None and rel_col == ctx.used.get("life_safety")
    if flags is not None and flags.any():
        lf, _pos = rank_metrics(per_item(flags), keys_t, k)
        life = {"n": lf["relevant"], "in_top_k": lf["hits_at_k"], "first_position": None if own else lf["first_position"], "last_position": lf["last_position"]}
    elif flags is not None:
        life = {"n": 0}

    by_group, more = None, 0
    grouped = ctx.groups(a["group_field"], first)
    if grouped:
        g, names = grouped
        sums = _group_sums(g, len(names), [torch.ones_like(rt), rt, rt * position])
        by_group, more = _group_rows(names, sums[:, 0], top_k, lambda i: {"relevant": int(sums[i, 1]), "mean_position": _div(sums[i, 2], sums[i, 1])})

    if not scores["relevant"]:
        return _Out(f"no rows marked in '{rel_col}': nothing to rank for among {n:,} rows", n, _rounded(metrics), None, _rounded(life) if life else None,
                    by_group, more, hint="Set label_field= or positive= to mark the items that matter.")
    parts = [
        f"{rel_col} recall@{kk} {_fmt(metrics['recall_at_k'])}, precision@{kk} {_fmt(metrics['precision_at_k'])}, ndcg {_fmt(metrics['ndcg_at_k'])}",
        f"all {_count(life['n'], 'life-safety row')} within the top {math.ceil(life['last_position']):,}" if life and life.get("last_position") else "",
        f"{base_name} recall@{kk} {_fmt(base.get('recall_at_k'))}, mean {sig(base.get('mean_position'), 3)}",
        f"first at position {sig(metrics['first_position'], 3)}, mean {sig(metrics['mean_position'], 3)}",
        f"{scores['relevant']:,} of {n:,} rows matter",
    ]
    return _Out(_summary(parts), n, _rounded(metrics), _rounded(base), _rounded(life) if life else None, by_group, more)


def _clustering(ctx: _Ctx, a: dict[str, Any]) -> _Out:
    pred = ctx.pred
    top_k = int(a["top_k"])
    ccol = require(pred, a["cluster_field"], "cluster_field") if a["cluster_field"] else ctx.cluster_column()
    if not ccol:
        raise ToolFail(
            "predictions have no cluster column",
            hint=f"Set cluster_field= to the column holding the predicted cluster id (default: cluster_id, else claim_id). Columns: {list(map(str, pred.columns))[:30]}",
        )
    if a["truth_cluster_field"]:
        t_df, tcol = ctx.named(a["truth_cluster_field"], "truth_cluster_field")
    else:
        hit = ctx.truth_first(TRUE_CLUSTER_NAMES)
        if hit and hit[0] is pred and hit[1] == ccol:
            hit = None
        if not hit:
            raise ToolFail(
                "no true cluster column",
                hint=f"Set truth_cluster_field= to the column holding the true group (default: incident_id). Columns: {list(map(str, (ctx.truth if ctx.truth is not None else pred).columns))[:30]}",
            )
        t_df, tcol = hit
    ctx.used.update(cluster=ccol, truth_cluster=tcol)

    t_codes, t_names = pd.factorize(t_df[tcol], use_na_sentinel=True)
    c_codes, _c_names = pd.factorize(pred[ccol], use_na_sentinel=True)
    keep = t_codes >= 0
    skipped = int((~keep).sum())
    skip_at = len(ctx.warnings)
    if skipped:
        ctx.warnings.append(f"{_count(skipped)} skipped: no true '{tcol}'")
    n = int(keep.sum())
    if n == 0:
        return _Out(f"no rows with a true '{tcol}' to score", 0, hint="Check truth_cluster_field: every value is missing.")
    alone = c_codes < 0
    if alone[keep].any():
        ctx.warnings.append(f"{_count(int(alone[keep].sum()))} counted as its own cluster each: no predicted '{ccol}'")
        c_codes = np.where(alone, c_codes.max() + 1 + np.cumsum(alone), c_codes)
    ct, tt = device.tensor(c_codes[keep], dtype=None), device.tensor(t_codes[keep], dtype=None)
    scores, parts_t = cluster_metrics(ct, tt)
    mixed = None
    if skipped:
        loose = c_codes[~keep]
        loose = loose[loose >= 0]
        mixed = torch.zeros(max(int(c_codes.max()), 0) + 1, dtype=F64, device=ct.device)
        if len(loose):
            mixed[device.tensor(loose, dtype=None)] = 1.0
        in_scored = torch.zeros_like(mixed)
        in_scored[ct] = 1.0
        mixed = mixed * in_scored
        n_mixed = int((mixed > 0).sum())
        if n_mixed:
            n_loose = int((mixed[device.tensor(loose, dtype=None)] > 0).sum())
            ctx.warnings.insert(skip_at + 1, f"{_count(n_mixed, 'predicted cluster')} {'mixes' if n_mixed == 1 else 'mix'} {_count(n_loose)} with no true '{tcol}' "
                                f"and rows that have one: pair and B-cubed scores cannot see those merges")
    if scores["pair_precision"] is None:
        ctx.warnings.append("no two rows share a predicted cluster: pair_precision is undefined")
    if scores["pair_recall"] is None:
        ctx.warnings.append("no two rows share a true cluster: pair_recall is undefined")
    keep_keys = ("pair_precision", "pair_recall", "pair_f1", "bcubed_precision", "bcubed_recall", "bcubed_f1", "clusters_pred", "clusters_true")
    metrics = {key: scores[key] for key in keep_keys}
    alone_recall = scores["clusters_true"] / n
    base = {"name": "no_merging", "bcubed_precision": 1.0, "bcubed_recall": alone_recall, "bcubed_f1": 2 * alone_recall / (1 + alone_recall), "clusters_pred": n}

    life = None
    life_text = ""
    flags = ctx.flag("life_safety")
    if flags is not None:
        nij, ci, tj, kc, kt = (parts_t[key] for key in ("nij", "ci", "tj", "kc", "kt"))
        biggest = torch.zeros(kc, dtype=F64, device=nij.device).scatter_reduce_(0, ci, nij, reduce="amax", include_self=True)
        leads = torch.zeros(kt, dtype=F64, device=nij.device).scatter_reduce_(0, tj, (nij == biggest[ci]).to(F64), reduce="amax", include_self=True)
        urgent = torch.zeros(kt, dtype=F64, device=nij.device).scatter_reduce_(0, tt, device.tensor(flags[keep].astype(np.float64)), reduce="amax", include_self=True)
        hidden = (urgent > 0) & (leads == 0)
        n_urgent, n_hidden = torch.stack([(urgent > 0).sum(), hidden.sum()]).tolist()
        which = device.numpy(torch.nonzero(hidden).squeeze(1)[:top_k])
        life = {"n": n_urgent, "missed": n_hidden, "missed_ids": [snippet(t_names[i], 40) for i in which] or None}
        life_text = f"life safety {n_hidden:,} of {n_urgent:,} incidents hidden inside another cluster" if n_urgent else ""
        if mixed is not None and n_urgent:
            shares = torch.zeros(kt, dtype=F64, device=nij.device).scatter_reduce_(0, tt, mixed[ct], reduce="amax", include_self=True)
            sharing = (urgent > 0) & (shares > 0)
            n_share = int(sharing.sum())
            if n_share:
                life["share_no_incident"] = n_share
                life["share_ids"] = [snippet(t_names[i], 40) for i in device.numpy(torch.nonzero(sharing).squeeze(1)[:top_k])]
                life_text = (f"life safety: {_count(n_share, 'incident')} {'shares' if n_share == 1 else 'share'} a cluster with reports that have "
                             f"no incident ({n_hidden:,} of {n_urgent:,} hidden)")

    by_group, more = None, 0
    grouped = ctx.groups(a["group_field"], keep)
    if grouped:
        g, names = grouped
        sums = _group_sums(g, len(names), [torch.ones_like(parts_t["item_p"]), parts_t["item_p"], parts_t["item_r"]])
        by_group, more = _group_rows(
            names, sums[:, 0], top_k,
            lambda i: {"bcubed_precision": _div(sums[i, 1], sums[i, 0]), "bcubed_recall": _div(sums[i, 2], sums[i, 0])},
        )

    parts = [
        f"pair precision {_fmt(metrics['pair_precision'])}, recall {_fmt(metrics['pair_recall'])}; B-cubed F1 {_fmt(metrics['bcubed_f1'])}",
        life_text,
        f"{metrics['clusters_pred']:,} predicted vs {_count(metrics['clusters_true'], 'true cluster')}",
        f"n {n:,}",
    ]
    return _Out(_summary(parts), n, _rounded(metrics), _rounded(base), _rounded(life) if life else None, by_group, more)


def _numeric(ctx: _Ctx, a: dict[str, Any]) -> _Out:
    pred = ctx.pred
    top_k = int(a["top_k"])
    if a["label_field"]:
        lab_df, lab_col = ctx.named(a["label_field"], "label_field")
    else:
        side = ctx.truth if ctx.truth is not None else pred
        col = _find(side, LABEL_NAMES + VALUE_LABEL_NAMES, numeric=True)
        if not col:
            raise ToolFail(
                "no numeric ground-truth column",
                hint=f"Set label_field= to the column holding the measured value. Columns: {list(map(str, side.columns))[:30]}",
            )
        lab_df, lab_col = side, col
    taken = (lab_col,) if lab_df is pred else ()
    pcol = require(pred, a["score_field"], "score_field") if a["score_field"] else _find(pred, SCORE_NAMES + VALUE_NAMES, numeric=True, exclude=taken)
    if not pcol:
        raise ToolFail(
            "predictions have no numeric estimate column",
            hint=f"Set score_field= to the column holding the predicted number. Columns: {list(map(str, pred.columns))[:30]}",
        )
    for what, df, col in (("score_field", pred, pcol), ("label_field", lab_df, lab_col)):
        if not _is_num(df[col]) and np.isnan(_floats(df[col])).all():
            raise ToolFail(f"{what} '{col}' has no numeric values", hint="Name a numeric column, or set task='classification' for labels.")
    ctx.used.update(score=pcol, label=lab_col)
    x, y = _floats(pred[pcol]), _floats(lab_df[lab_col])
    valid = ~(np.isnan(x) | np.isnan(y))
    skipped = int((~valid).sum())
    if skipped:
        ctx.warnings.append(f"{_count(skipped)} skipped: no numeric prediction or truth")
    n = int(valid.sum())
    if n == 0:
        return _Out("no rows with both a numeric prediction and a numeric truth", 0, hint="Check score_field and label_field.")
    xt, yt = device.tensor(x[valid]), device.tensor(y[valid])
    scores = numeric_metrics(xt, yt)
    metrics: dict[str, Any] = {key: scores[key] for key in ("mae", "rmse", "bias")}
    base = {"name": "mean_of_truth", "mae": scores["baseline_mae"], "rmse": scores["baseline_rmse"]}

    cover_text = ""
    lo_col, hi_col = _find(pred, LO_NAMES, numeric=True), _find(pred, HI_NAMES, numeric=True)
    if lo_col and hi_col:
        lo, hi = device.tensor(_floats(pred[lo_col])[valid]), device.tensor(_floats(pred[hi_col])[valid])
        bounded = ~(torch.isnan(lo) | torch.isnan(hi))
        inside = bounded & (yt >= lo) & (yt <= hi)
        n_bounded, n_inside = torch.stack([bounded.sum(), inside.sum()]).tolist()
        if n_bounded:
            metrics["coverage"] = n_inside / n_bounded
            metrics["interval_rows"] = n_bounded
            ctx.used["interval"] = f"{lo_col}..{hi_col}"
            cover_text = f"{100 * n_inside / n_bounded:.0f}% of truths inside {lo_col}-{hi_col}"

    by_group, more = None, 0
    grouped = ctx.groups(a["group_field"], valid)
    if grouped:
        g, names = grouped
        err = xt - yt
        sums = _group_sums(g, len(names), [torch.ones_like(err), err.abs(), err])
        by_group, more = _group_rows(names, sums[:, 0], top_k, lambda i: {"mae": _div(sums[i, 1], sums[i, 0]), "bias": _div(sums[i, 2], sums[i, 0])})

    parts = [
        f"MAE {sig(metrics['mae'], 3)}, RMSE {sig(metrics['rmse'], 3)}, bias {sig(metrics['bias'], 3):+g}",
        cover_text,
        f"predicting the mean truth: MAE {sig(base['mae'], 3)}",
        f"n {n:,}",
    ]
    return _Out(_summary(parts), n, _rounded(metrics), _rounded(base), None, by_group, more)


_EVALUATORS = {"classification": _classification, "ranking": _ranking, "clustering": _clustering, "numeric": _numeric}


@tool
def evaluate_predictions(
    predictions: Annotated[
        str | list[dict[str, Any]],
        Field(description='Table to score, with a verdict, score, rank or cluster per row.'),
    ],
    truth: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Ground truth joined on id (is_true, label, incident_id, life_safety). Omit when predictions hold the label.'),
    ] = None,
    id_field: Annotated[
        str | None,
        Field(description='Prediction id column for the join; a column of id lists (member_ids) scores the row once per id.'),
    ] = None,
    truth_id_field: Annotated[str | None, Field(description='Truth id column (else id).')] = None,
    pred_field: Annotated[
        str | None,
        Field(description='Predicted-label column (else verdict): confirmed/probable = positive, refuted/unlikely = negative, unverified = abstained.'),
    ] = None,
    score_field: Annotated[
        str | None,
        Field(description='Score or estimate column (else p, then score); higher = more likely positive or earlier (rank counts 1 first).'),
    ] = None,
    label_field: Annotated[
        str | None,
        Field(description='Ground-truth column (else is_true, then label); for ranking, the rows that matter (else life_safety).'),
    ] = None,
    positive: Annotated[
        str | bool | int | float | None,
        Field(description="Label value counted positive; a high score must point to it. Default: true-like values, or 'spoofed' for spoofed|real labels."),
    ] = None,
    task: Annotated[
        Literal["auto", "classification", "ranking", "clustering", "numeric"],
        Field(description='What to evaluate; auto picks from the columns (rank = ranking, verdict or score = classification).'),
    ] = "auto",
    cluster_field: Annotated[
        str | None,
        Field(description='Predicted cluster column (else cluster_id, then claim_id when it is not the row id).'),
    ] = None,
    truth_cluster_field: Annotated[str | None, Field(description='True cluster column (else incident_id).')] = None,
    k: Annotated[int, Field(description='Cut-off for precision@k, recall@k and ndcg@k.', ge=1)] = 10,
    cost_fp: Annotated[float, Field(description='Cost of a false positive (false dispatch), any unit.', ge=0)] = 1.0,
    cost_fn: Annotated[float, Field(description='Cost of a false negative (missed hazard), same unit.', ge=0)] = 5.0,
    threshold: Annotated[
        float,
        Field(description='Score at or above which a row is positive when there is no label column; also where cost_at_threshold is taken.'),
    ] = 0.5,
    group_field: Annotated[str | None, Field(description='Column to break the headline metric down by.')] = None,
    top_k: Annotated[int, Field(description='Groups, confusions and missed ids to list.', ge=1, le=50)] = 10,
) -> dict[str, Any]:
    """Evaluate predictions against ground truth: score a tool's verdicts, probabilities, ranking, clusters or
    numeric estimates, joined to a truth table on id.

    Returns task, n, matched/unmatched, metrics (fn = missed hazards, fp = false dispatches, precision, recall of
    decided rows, recall_all, auc, calibration, cost-optimal threshold; precision@k, ndcg; pair and B-cubed F1;
    mae), a baseline, life_safety misses and by_group.
    Not for rating sources (use score_sources).
    """
    if k < 1 or cost_fp < 0 or cost_fn < 0 or not (math.isfinite(cost_fp) and math.isfinite(cost_fn) and math.isfinite(threshold)):
        raise ToolFail(
            f"k={k}, cost_fp={cost_fp}, cost_fn={cost_fn}, threshold={threshold} are not all usable",
            hint="k must be at least 1, cost_fp and cost_fn finite and not negative, threshold a finite number.",
        )
    top_k = min(50, max(1, int(top_k)))
    pred = _table(predictions, "predictions")
    args = {
        "pred_field": pred_field, "score_field": score_field, "label_field": label_field, "positive": positive,
        "cluster_field": cluster_field, "truth_cluster_field": truth_cluster_field, "k": k, "cost_fp": cost_fp,
        "cost_fn": cost_fn, "threshold": threshold, "group_field": group_field, "top_k": top_k,
    }
    matched = unmatched = None
    if truth is not None:
        truth_df = _table(truth, "truth")
        ctx, info = _join(pred, truth_df, id_field, truth_id_field)
        matched, unmatched = info["matched"], info["unmatched"]
        if unmatched["predictions"]:
            ctx.warnings.append(f"{_count(unmatched['predictions'], 'prediction')} not scored: no truth row with that id")
        if ctx.unpredicted_life_safety:
            ctx.warnings.append(f"{_count(ctx.unpredicted_life_safety, 'life-safety truth row')} not scored: no prediction with that id, check none was dropped")
        if matched == 0:
            mine, theirs = info["sample"]
            return ok(
                f"0 of {len(pred):,} predictions match a truth id: nothing scored",
                task=None if task == "auto" else task, n=0, matched=0, unmatched=unmatched, used=ctx.used,
                hint=f"Prediction ids look like '{mine}', truth ids like {theirs}: set id_field= (and truth_id_field=) to columns holding the same ids.",
            )
    else:
        ctx = _Ctx(pred=pred, truth=None, source=pred, id_col=require(pred, id_field, "id_field") if id_field else None)
    if not len(ctx.pred):
        return ok("no prediction rows to score", task=None if task == "auto" else task, n=0, hint="The predictions table is empty.")

    picked = task if task != "auto" else _pick_task(ctx, args)
    out = _EVALUATORS[picked](ctx, args)
    if ctx.expanded:
        rows, ids = ctx.expanded
        unit = (f"each of {out.n:,} rows holds one place in the order and matters when any id in '{ctx.id_col}' does" if picked == "ranking"
                else f"each row is scored once per id in '{ctx.id_col}': {rows:,} rows cover {ids:,} ids")
        ctx.assumptions.insert(0, unit)
    return ok(
        out.summary,
        task=picked,
        n=out.n,
        matched=matched,
        unmatched=unmatched,
        used=ctx.used or None,
        metrics=out.metrics,
        baseline=out.baseline,
        life_safety=out.life_safety,
        confusions=out.confusions,
        by_group=out.by_group,
        more=out.more,
        assumptions=ctx.assumptions or None,
        warnings=ctx.warnings or None,
        hint=out.hint,
    )
