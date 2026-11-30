"""detect_coordination: accounts that repeatedly post near-identical text within seconds of each other."""

from __future__ import annotations

import math
import re
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, cap, cut_as_of, device, dumps, iso, models, ok, pct, require, resolve, roles, save, seconds, sig, sim, snippet, texts, tool

MAX_POSTS = 200_000
MAX_PAIRS = 30_000_000
MAX_CELLS = 1_500_000_000
BLOCK_CELLS = 8_000_000
BLOCK_ROWS = 4096
REFERENCE = 2
CHANCE_SHARE = 0.2
BURST_ALPHA = 0.05
BURST_FLOOR = 0.1
BURST_TIGHT = 2.5
BURST_INNER = 0.25
BUDGET_CHARS = 3900

_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_REPOST = re.compile(r"^\s*(?:rt\s+)?(?:@\w+[:,]?\s*)+", re.I)
_SPACE = re.compile(r"\s+")
_BLANK = ("", "none", "null", "nan", "na", "n/a")


def _clean_text(values: list[str]) -> list[str]:
    """Text as embedded: links and leading 'RT @name:' removed so a repost matches its original. CPU: string work."""
    return [_SPACE.sub(" ", _REPOST.sub("", _URL.sub(" ", v))).strip() for v in values]


def _sync_pairs(
    x: torch.Tensor, t: torch.Tensor, account: torch.Tensor, text_sim: float, window_s: float, reference: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Post pairs (i < j) by different accounts with cosine >= text_sim and a time gap <= window_s.

    Posts are sorted by time, so each block of rows is compared only with the
    posts up to the end of its time window (sim.pairs_above on the compute
    device). Also returns, per post, how many such partners it has between 1
    and 1 + `reference` windows away: those cannot be synchronised, so they
    measure how often look-alike posts land near each other by chance.
    """
    n = x.shape[0]
    stamp = device.numpy(t)
    reach = window_s * (1 + reference)
    ends = np.searchsorted(stamp, stamp + reach, side="right")
    out_i, out_j, total, a = [], [], 0, 0
    later = torch.zeros(n, dtype=torch.long, device=x.device)
    while a < n:
        b = min(n, a + BLOCK_ROWS)
        while b - a > 1 and (b - a) * (int(ends[b - 1]) - a) > BLOCK_CELLS:
            b = a + (b - a) // 2
        i, j, _ = sim.pairs_above(x[a:b], text_sim, y=x[a : int(ends[b - 1])])
        ti, tj = device.tensor(i + a, dtype=None), device.tensor(j + a, dtype=None)
        gap = t[tj] - t[ti]
        cross = (tj > ti) & (account[ti] != account[tj])
        keep = cross & (gap <= window_s)
        apart = cross & (gap > window_s) & (gap <= reach)
        later += torch.bincount(torch.cat([ti[apart], tj[apart]]), minlength=n)
        out_i.append(ti[keep])
        out_j.append(tj[keep])
        total += int(keep.sum())
        if total > MAX_PAIRS:
            raise ToolFail(
                f"more than {MAX_PAIRS:,} near-identical post pairs within {window_s:g} s",
                hint="Lower window_s, raise text_sim, or narrow the posts to one topic or time range with query_data.",
            )
        a = b
    return torch.cat(out_i), torch.cat(out_j), later


def _chance_links(activity: torch.Tensor, rate: float, shared: int) -> float:
    """Expected number of account pairs reaching `shared` co-posts by chance alone.

    `rate` is the chance that two posts by different accounts are near-identical
    and fall inside the window. A pair of accounts with a and b posts then
    co-posts Poisson(rate * a * b) times; the sum over all account pairs is
    taken over activity levels, so it never enumerates the pairs.
    """
    level, count = torch.unique(activity[activity > 0], return_counts=True)
    if not level.numel() or rate <= 0:
        return 0.0
    level, count = level.to(device.F64), count.to(device.F64)
    mean = rate * level[:, None] * level[None, :]
    tail = torch.special.gammainc(torch.full_like(mean, float(shared)), mean)
    both = (count[:, None] * count[None, :] * tail).sum() - (count * torch.diagonal(tail)).sum()
    return float(both) / 2


def _group_median(v: torch.Tensor, lab: torch.Tensor, k: int) -> torch.Tensor:
    """Median of `v` per group; NaN for an empty group."""
    order = torch.argsort(v, stable=True)
    order = order[torch.argsort(lab[order], stable=True)]
    v = v[order]
    count = torch.bincount(lab, minlength=k)
    start = torch.cumsum(count, 0) - count
    some = count > 0
    out = torch.full((k,), float("nan"), dtype=v.dtype, device=v.device)
    out[some] = (v[(start + (count - 1) // 2)[some]] + v[(start + count // 2)[some]]) / 2
    return out


def _distinct_per(group: torch.Tensor, item: torch.Tensor, k: int, n_items: int) -> torch.Tensor:
    """Number of distinct items seen in each of `k` groups."""
    return torch.bincount(torch.unique(group * n_items + item) // n_items, minlength=k)


@tool
def detect_coordination(
    posts: Annotated[
        str | list[dict[str, Any]],
        Field(description='Posts with account, text and time columns.'),
    ],
    account_field: Annotated[str | None, Field(description='Posting account column.')] = None,
    text_field: Annotated[str | None, Field(description='Post text column.')] = None,
    time_field: Annotated[str | None, Field(description='Post time column.')] = None,
    window_s: Annotated[float, Field(description='Most seconds between two posts to count as synchronised.', gt=0)] = 120,
    text_sim: Annotated[float, Field(description='Minimum text cosine to count as near-identical.', gt=0, le=1)] = 0.9,
    min_accounts: Annotated[int, Field(description='Smallest group of linked accounts to report.', ge=2)] = 3,
    min_shared: Annotated[
        int,
        Field(description='Synchronised co-posts needed to link two accounts (1 = a single one).', ge=1),
    ] = 2,
    as_of: Annotated[str | None, Field(description='Use only posts received by this time.')] = None,
    top_k: Annotated[int, Field(description='Groups to return.', ge=1, le=50)] = 10,
    save_as: Annotated[str | None, Field(description='Handle for the posts tagged with group_id.')] = None,
) -> dict[str, Any]:
    """Detect coordinated posting: groups of accounts that repeatedly post near-identical text within seconds of each
    other, and how concentrated amplification is. Reports a pattern; never labels an account a bot or inauthentic.

    Returns groups (accounts, repeated|single_burst, sync_score, median_gap_s, shared_text), top amplifiers,
    concentration (post share of the top 1% of accounts) and a handle of posts tagged with group_id. Not for
    merging duplicate reports (use cluster_reports).
    """
    df = resolve(posts, what="posts")
    account_col = require(df, account_field, "account_field") if account_field else None
    found = roles(df, source=account_col, text=text_field, time=time_field)
    columns = list(map(str, df.columns))[:30]
    if not found.source:
        raise ToolFail("no account column found in posts", hint=f"Set account_field to the column naming who posted. Columns: {columns}")
    if not found.text:
        raise ToolFail("no text column found in posts", hint=f"Set text_field to the column holding the post text. Columns: {columns}")
    if not found.time:
        raise ToolFail("no time column found in posts", hint=f"Set time_field: synchronised posting cannot be judged without post times. Columns: {columns}")
    if not 0 < text_sim <= 1 or window_s <= 0 or min_accounts < 2 or min_shared < 1:
        raise ToolFail(
            "text_sim must be in (0, 1], window_s positive, min_accounts at least 2 and min_shared at least 1",
            hint="Example: text_sim=0.9, window_s=120, min_accounts=3, min_shared=2.",
        )
    top_k = max(1, min(int(top_k), 50))
    used = {"account": found.source, "text": found.text, "time": found.time}
    df = cut_as_of(df, as_of, found.time).reset_index(drop=True)
    if not len(df):
        return ok(f"0 posts received by {as_of}", rows=[], total=0, used=used, hint="No post is that early; use a later as_of.")
    if len(df) > MAX_POSTS:
        raise ToolFail(
            f"{len(df):,} posts is more than detect_coordination handles in one call ({MAX_POSTS:,})",
            hint="Narrow the posts first with query_data (a time range or a topic), then scan each part.",
        )

    names = df[found.source].astype("string").str.strip()
    names = names.mask(names.str.lower().isin(_BLANK))
    acct_code, acct_names = pd.factorize(names)
    wording = _clean_text(texts(df, found.text))
    stamp = seconds(df[found.time])
    has_account = acct_code >= 0
    usable = has_account & np.isfinite(stamp) & np.array([bool(w) for w in wording], dtype=bool)
    rows = np.flatnonzero(usable)
    rows = rows[np.argsort(stamp[rows], kind="stable")]
    n, n_accounts = len(rows), len(acct_names)
    if not n_accounts:
        raise ToolFail(f"account column '{found.source}' is empty", hint=f"Set account_field to the column naming who posted. Columns: {columns}")
    ordered = stamp[rows]
    spans = [int((np.searchsorted(ordered, ordered + window_s * m, side="right") - np.arange(n)).sum()) for m in (1, 1 + REFERENCE)]
    if spans[0] > MAX_CELLS:
        raise ToolFail(
            f"{n:,} posts need {spans[0]:,} text comparisons inside a {window_s:g}-second window, more than one call allows",
            hint="Lower window_s, or narrow the posts to one topic or time range with query_data.",
        )
    reference = REFERENCE if spans[1] <= MAX_CELLS else 0

    volume = torch.bincount(device.tensor(acct_code[has_account], dtype=None), minlength=max(n_accounts, 1))
    n_posts_all = int(volume.sum())
    ranked = torch.argsort(volume, descending=True, stable=True)
    top_n = max(1, math.ceil(0.01 * n_accounts))
    top_share = float(volume[ranked[:top_n]].sum()) / max(n_posts_all, 1)

    word_code, distinct = pd.factorize(np.asarray(wording, dtype=object)[rows])
    vectors, backend = models.embed(list(distinct))
    x = vectors[device.tensor(word_code, dtype=None)]
    t = device.tensor(ordered)
    account = device.tensor(acct_code[rows], dtype=None)
    i, j, later = _sync_pairs(x, t, account, float(text_sim), float(window_s), reference) if n > 1 else (account[:0], account[:0], account[:0])
    n_pairs = int(i.numel())

    group_of = torch.full((max(n_accounts, 1),), -1, dtype=torch.long, device=account.device)
    n_groups, n_links, by_chance, clean_at, weak = 0, 0, 0.0, None, False
    firm = torch.zeros(0, dtype=torch.bool, device=account.device)
    most = torch.zeros(0, dtype=torch.long, device=account.device)
    if n_pairs:
        ai, aj = account[i], account[j]
        low, high = torch.minimum(ai, aj), torch.maximum(ai, aj)
        duo, duo_of = torch.unique(low * n_accounts + high, return_inverse=True)
        low_post, high_post = torch.where(ai < aj, i, j), torch.where(ai < aj, j, i)
        shared = torch.minimum(_distinct_per(duo_of, low_post, duo.numel(), n), _distinct_per(duo_of, high_post, duo.numel(), n))
        repeat = shared >= min_shared
        n_links = int(repeat.sum())
        burst_link = torch.zeros_like(repeat)
        beyond = repeat.clone()
        if reference:
            band = window_s * reference
            near_w = (t - t[0]).clamp(max=window_s) + (t[-1] - t).clamp(max=window_s)
            far_w = (t - t[0] - window_s).clamp(0, band) + (t[-1] - t - window_s).clamp(0, band)
            density = float(later.sum()) / float(far_w.sum()) if float(far_w.sum()) > 0 else 0.0
            scale = float(near_w.sum()) / float(far_w.sum()) if float(far_w.sum()) > 0 else 0.0
            usual = torch.where(far_w > 0, later.to(device.F64) * near_w / far_w.clamp(min=1e-9), 0.0)
            usual = torch.maximum(usual, (density * near_w).clamp(min=BURST_FLOOR))
            ends = torch.cat([i, j])
            crowd = _distinct_per(ends, torch.cat([aj, ai]), n, n_accounts)
            rare = torch.special.gammainc(crowd.to(device.F64).clamp(min=1), usual) * n < BURST_ALPHA
            mates = torch.bincount(ends, minlength=n).to(device.F64)
            mean_gap = torch.zeros(n, dtype=device.F64, device=t.device).index_add_(0, ends, (t[j] - t[i]).repeat(2)) / mates.clamp(min=1)
            tight = ((window_s / 2 - mean_gap) * torch.sqrt(12 * mates) / window_s >= BURST_TIGHT) & (mean_gap <= BURST_INNER * window_s)
            burst = (crowd >= min_accounts - 1) & rare & tight
            burst_link[duo_of[burst[i] | burst[j]]] = True
            if n_links:
                activity = torch.bincount(account, minlength=n_accounts)
                cross = n * (n - 1) / 2 - float((activity * (activity - 1)).sum()) / 2
                rate = float(later.sum()) / 2 * scale / max(cross, 1.0)
                by_chance = _chance_links(activity, rate, min_shared)
                weak = by_chance >= max(1.0, CHANCE_SHARE * n_links)
                if weak:
                    clean_at = next((s for s in range(min_shared + 1, min_shared + 12) if _chance_links(activity, rate, s) < 0.5), None)
                    beyond = shared >= clean_at if clean_at else torch.zeros_like(repeat)
        linked = repeat | burst_link
        low_acct, high_acct = duo // n_accounts, duo % n_accounts
        part = device.tensor(sim.components(n_accounts, device.numpy(low_acct[linked]), device.numpy(high_acct[linked])), dtype=None)
        big = torch.bincount(part)[part] >= min_accounts
        if bool(big.any()):
            _, compact = torch.unique(part[big], return_inverse=True)
            group_of[big] = compact
            n_groups = int(compact.max()) + 1
            solid = linked & (beyond | burst_link) & (group_of[low_acct] >= 0)
            firm = torch.zeros(n_groups, dtype=torch.bool, device=account.device)
            firm[group_of[low_acct[solid]]] = True
            inside = linked & (group_of[low_acct] >= 0)
            most = torch.zeros(n_groups, dtype=shared.dtype, device=account.device).scatter_reduce_(0, group_of[low_acct[inside]], shared[inside], reduce="amax")

    post_group = group_of[account]
    in_sync = torch.zeros(n, dtype=torch.bool, device=account.device)
    items: list[dict[str, Any]] = []
    label_of = np.empty(0, dtype=object)
    n_firm = int(firm.sum())
    if n_groups:
        inside = (post_group[i] >= 0) & (post_group[i] == post_group[j])
        gi, gj, gg = i[inside], j[inside], post_group[i][inside]
        in_sync[gi] = True
        in_sync[gj] = True
        degree = torch.bincount(torch.cat([gi, gj]), minlength=n)
        size = torch.bincount(group_of[group_of >= 0], minlength=n_groups)
        n_posts = torch.bincount(post_group[post_group >= 0], minlength=n_groups)
        n_sync = torch.bincount(post_group[in_sync], minlength=n_groups)
        gap = _group_median(t[gj] - t[gi], gg, n_groups)
        first = torch.full((n_groups,), float("inf"), dtype=t.dtype, device=t.device).scatter_reduce_(0, post_group[in_sync], t[in_sync], reduce="amin")
        last = torch.full((n_groups,), float("-inf"), dtype=t.dtype, device=t.device).scatter_reduce_(0, post_group[in_sync], t[in_sync], reduce="amax")
        peak = torch.zeros(n_groups, dtype=degree.dtype, device=t.device).scatter_reduce_(0, post_group[in_sync], degree[in_sync], reduce="amax")
        pos = torch.arange(n, device=t.device)
        is_peak = in_sync & (degree == peak[post_group.clamp(min=0)])
        lead = torch.full((n_groups,), n, dtype=torch.long, device=t.device).scatter_reduce_(0, post_group[is_peak], pos[is_peak], reduce="amin")
        acct_sync = torch.bincount(account[in_sync], minlength=n_accounts)
        weight = torch.round(size * n_sync / n_posts.clamp(min=1) * 1e6)
        order = torch.argsort(first, stable=True)
        order = order[torch.argsort(weight[order], descending=True, stable=True)]
        order = device.numpy(order[torch.argsort(firm[order].long(), descending=True, stable=True)])

        size, n_posts, n_sync, gap, first, last, lead, firm_np, most_np = (device.numpy(v) for v in (size, n_posts, n_sync, gap, first, last, lead, firm, most))
        digits = max(2, len(str(n_groups)))
        label_of = np.empty(n_groups, dtype=object)
        label_of[order] = [f"G{r + 1:0{digits}d}" for r in range(n_groups)]
        group_np, sync_np = device.numpy(group_of), device.numpy(acct_sync)
        is_time = pd.api.types.is_datetime64_any_dtype(df[found.time])
        when = (lambda s: iso(pd.Timestamp(s, unit="s", tz="UTC"))) if is_time else (lambda s: sig(s, 10))
        raw = df[found.text]
        for g in cap(order.tolist(), top_k)[0]:
            members = np.flatnonzero(group_np == g)
            members = members[np.lexsort((np.asarray(acct_names[members], dtype=str), -sync_np[members]))]
            items.append(
                {
                    "group_id": label_of[g],
                    "n_accounts": int(size[g]),
                    "accounts": [str(a) for a in acct_names[members[:5]]],
                    "n_posts": int(n_posts[g]),
                    "pattern": "repeated" if most_np[g] >= 2 else "single_burst",
                    "sync_score": sig(n_sync[g] / max(int(n_posts[g]), 1), 3),
                    "median_gap_s": sig(gap[g], 3),
                    "shared_text": snippet(raw.iloc[rows[lead[g]]], 120),
                    "first": when(first[g]),
                    "last": when(last[g]),
                }
            )
            if weak:
                items[-1]["evidence"] = "beyond_chance" if firm_np[g] else "chance_level"

    tag = np.full(len(df), None, dtype=object)
    flag = np.zeros(len(df), dtype=bool)
    if n_groups:
        code = device.numpy(group_of)[np.where(has_account, acct_code, 0)]
        member = has_account & (code >= 0)
        tag[member] = label_of[code[member]]
        flag[rows] = device.numpy(in_sync)
    out_df = df.copy()
    out_df["group_id"] = tag
    out_df["coordinated"] = flag
    handle = save(out_df, save_as=save_as, source=posts, suffix="coordination", note="posts tagged with coordination group_id", roles_map=found.as_dict())

    amplifiers = []
    for a in device.numpy(ranked[:5]).tolist() if n_accounts else []:
        entry = {"account": str(acct_names[a]), "posts": int(volume[a]), "share_pct": pct(int(volume[a]) / max(n_posts_all, 1))}
        if n_groups and int(group_of[a]) >= 0:
            entry["group_id"] = label_of[int(group_of[a])]
        amplifiers.append(entry)
    grouped_accounts = int((group_of >= 0).sum())
    plural = "s" if n_groups != 1 else ""
    if not n_groups:
        head = f"no coordinated group in {n_posts_all:,} posts by {n_accounts:,} accounts"
    elif weak and not n_firm:
        head = f"{n_groups} candidate group{plural}: {n_links:,} repeat links between accounts, ~{by_chance:,.0f} expected by chance alone"
    elif weak and n_firm < n_groups:
        head = f"{n_groups} group{plural}, {n_firm} beyond chance: {grouped_accounts:,} accounts, {int(in_sync.sum()):,} posts in sync"
    else:
        head = f"{n_groups} coordinated group{plural}: {grouped_accounts:,} accounts, {int(in_sync.sum()):,} posts in sync"
    summary = f"{head}; top 1% of accounts ({top_n:,}) made {pct(top_share)}% of {n_posts_all:,} posts"
    warnings = []
    if int((~has_account).sum()):
        warnings.append(f"{int((~has_account).sum())} posts have no account: left out")
    unusable = int((has_account & ~usable).sum())
    if unusable:
        warnings.append(f"{unusable} posts have no text or time: counted for amplifiers, not tested for synchrony")
    if weak:
        warnings.append(
            f"busy feed: about {by_chance:,.0f} of the {n_links:,} account pairs that co-posted {min_shared}+ times within {window_s:g} s "
            "would do so by chance; " + ("groups marked chance_level may be coincidence" if n_firm < n_groups else "some accounts in these groups may be linked by coincidence")
        )
    if n_links and not reference:
        warnings.append("chance baseline not computed (too many posts per window): links may include coincidences")
    hint = None
    if weak:
        hint = f"Re-run with min_shared={clean_at} to drop the links chance explains." if clean_at else "Raise min_shared or lower window_s until the chance warning clears."
    elif not n_groups and n_accounts < min_accounts:
        hint = f"Only {n_accounts} distinct account{'s' if n_accounts != 1 else ''} in column '{found.source}', fewer than min_accounts={min_accounts}. Set account_field if another column names the posting account."
    elif not n_groups and not n_pairs:
        hint = f"No two accounts posted near-identical text within {window_s:g} s. Widen window_s or lower text_sim to look for looser patterns."
    elif not n_groups:
        hint = (
            f"{n_pairs:,} near-identical cross-account pairs within {window_s:g} s, but no {min_accounts}+ accounts linked by {min_shared}+ co-posts. "
            "Lower min_shared or min_accounts, or widen window_s, to look for weaker patterns."
        )
    out = ok(
        summary,
        rows=items,
        more=n_groups - len(items),
        total=n_groups,
        amplifiers=amplifiers,
        concentration={"top_1pct_accounts": top_n, "share_pct": pct(top_share), "accounts": n_accounts, "posts": n_posts_all},
        handle=handle,
        used=used,
        backend=backend,
        warnings=warnings or None,
        assumptions=[
            f"in sync = different accounts, text cosine >= {sig(text_sim, 3)} ({backend}), <= {window_s:g} s apart; accounts link after {min_shared}+ such co-posts"
            + (f", or one burst of {min_accounts}+ accounts too large and tight for chance" if reference and min_shared > 1 else ""),
            "a posting pattern, not a verdict: it does not show who runs an account, automation or intent"
            + ("" if backend == "hash-ngram" else "; a neural cosine also passes rewordings and same-template posts that differ in a name or number"),
        ],
        hint=hint,
    )
    while top_k <= 10 and len(out["rows"]) > 1 and len(dumps(out)) > BUDGET_CHARS:
        out["rows"] = out["rows"][:-1]
        out["more"] = n_groups - len(out["rows"])
    return out
