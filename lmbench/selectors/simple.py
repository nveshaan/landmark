"""Simple structural and random baselines."""
from __future__ import annotations

import numpy as np

from ..graph import pagerank


def _top_k(scores: np.ndarray, pool: np.ndarray, k: int, rng) -> np.ndarray:
    # random tie-breaking via a tiny jitter
    s = scores[pool] + 1e-12 * rng.random(len(pool))
    return pool[np.argsort(-s)[:k]]


def random_sel(ctx, k, rng, **_):
    return rng.choice(ctx.pool, size=k, replace=False)


def degree(ctx, k, rng, **_):
    return _top_k(ctx.degree.astype(float), ctx.pool, k, rng)


def pagerank_sel(ctx, k, rng, alpha=0.85, iters=100, **_):
    return _top_k(pagerank(ctx.A, alpha, iters), ctx.pool, k, rng)


def stratified(ctx, k, rng, **_):
    """Label-aware: as equal a number of random landmarks per class as possible."""
    yv = ctx.y_visible[ctx.pool]
    groups = {c: rng.permutation(ctx.pool[yv == c]) for c in np.unique(yv) if c >= 0}
    chosen, quota = [], {c: 0 for c in groups}
    while len(chosen) < k:
        progressed = False
        for c in sorted(groups, key=lambda c: len(groups[c])):
            if len(chosen) >= k:
                break
            if quota[c] < len(groups[c]):
                chosen.append(groups[c][quota[c]])
                quota[c] += 1
                progressed = True
        if not progressed:
            break
    return np.asarray(chosen)
