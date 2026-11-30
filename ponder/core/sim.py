"""Similarity and grouping kernels on the compute device.

All vectors are expected L2-normalised, so a dot product is a cosine. Every
function works in row blocks sized to free device memory; nothing here
materialises a full n x n matrix.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from . import device
from .result import ToolFail


def topk(query: torch.Tensor, corpus: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k cosine matches in `corpus` for each row of `query`: (scores [nq, k], index [nq, k])."""
    k = max(1, min(int(k), corpus.shape[0]))
    scores = np.empty((query.shape[0], k), dtype=np.float32)
    index = np.empty((query.shape[0], k), dtype=np.int64)
    step = device.row_chunk(corpus.shape[0] * 2, itemsize=4)
    for start in range(0, query.shape[0], step):
        block = query[start : start + step] @ corpus.T
        top = torch.topk(block, k, dim=1)
        scores[start : start + step] = device.numpy(top.values)
        index[start : start + step] = device.numpy(top.indices)
    device.mark()
    return scores, index


def pairs_above(
    x: torch.Tensor,
    threshold: float,
    y: torch.Tensor | None = None,
    max_pairs: int = 20_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs with cosine >= threshold: (i, j, sim).

    Within one set (`y=None`) each pair is returned once with i < j. With `y`,
    i indexes x and j indexes y. Stops with ToolFail past `max_pairs`.
    """
    other = x if y is None else y
    out_i: list[np.ndarray] = []
    out_j: list[np.ndarray] = []
    out_s: list[np.ndarray] = []
    step = device.row_chunk(other.shape[0] * 2, itemsize=4)
    total = 0
    cols = torch.arange(other.shape[0], device=other.device)
    for start in range(0, x.shape[0], step):
        block = x[start : start + step] @ other.T
        hit = block >= threshold
        if y is None:
            rows = torch.arange(start, start + block.shape[0], device=x.device)
            hit &= rows[:, None] < cols[None, :]
        r, c = torch.nonzero(hit, as_tuple=True)
        total += int(r.numel())
        if total > max_pairs:
            raise ToolFail(
                f"more than {max_pairs:,} pairs at similarity >= {threshold}",
                hint="Raise the similarity threshold, or filter the data first with query_data.",
            )
        out_i.append(device.numpy(r) + start)
        out_j.append(device.numpy(c))
        out_s.append(device.numpy(block[r, c]))
    device.mark()
    if not out_i:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
    return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_s)


def components(n: int, i: Any, j: Any) -> np.ndarray:
    """Connected-component label (0..c-1, ordered by first member) for each of `n` nodes given edges (i, j).

    Min-label propagation with pointer jumping, run on the compute device.
    """
    if n == 0:
        return np.empty(0, dtype=np.int64)
    labels = torch.arange(n, device=device.get())
    device.mark()
    src = torch.as_tensor(np.asarray(i, dtype=np.int64), device=device.get())
    dst = torch.as_tensor(np.asarray(j, dtype=np.int64), device=device.get())
    if src.numel():
        a, b = torch.cat([src, dst]), torch.cat([dst, src])
        while True:
            new = labels.clone()
            new.scatter_reduce_(0, b, labels[a], reduce="amin", include_self=True)
            new = new[new]
            if torch.equal(new, labels):
                break
            labels = new
    _, inverse = torch.unique(labels, sorted=True, return_inverse=True)
    return device.numpy(inverse).astype(np.int64)


def mmr(query: torch.Tensor, cand: torch.Tensor, relevance: Any, k: int, lam: float = 0.7) -> list[int]:
    """Maximal-marginal-relevance order: pick `k` candidates that are relevant and not redundant with each other.

    `query` is [d], `cand` is [n, d], `relevance` is the retrieval score per candidate (any scale; it is min-max scaled).
    """
    n = cand.shape[0]
    if n == 0:
        return []
    rel = device.tensor(np.asarray(relevance, dtype=np.float64), dtype=device.F32)
    span = float(rel.max() - rel.min())
    rel = (rel - rel.min()) / span if span > 0 else torch.ones_like(rel)
    sim = (cand @ cand.T).to(device.F32)
    chosen: list[int] = []
    redundancy = torch.zeros(n, device=cand.device, dtype=device.F32)
    taken = torch.zeros(n, device=cand.device, dtype=torch.bool)
    for _ in range(min(k, n)):
        score = lam * rel - (1 - lam) * redundancy
        score[taken] = -float("inf")
        pick = int(torch.argmax(score))
        chosen.append(pick)
        taken[pick] = True
        redundancy = torch.maximum(redundancy, sim[pick])
    return chosen
