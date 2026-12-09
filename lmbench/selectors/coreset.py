"""Coverage / clustering baselines."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def kcenter(ctx, k, rng, **_):
    """Greedy farthest-first traversal (k-Center coreset, Sener & Savarese 2018)
    in the multi-hop representation Z."""
    Z = ctx.Z[ctx.pool].astype(np.float64)
    first = int(np.argmin(((Z - Z.mean(0)) ** 2).sum(1)))
    chosen = [first]
    dist = ((Z - Z[first]) ** 2).sum(1)
    for _ in range(k - 1):
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, ((Z - Z[nxt]) ** 2).sum(1))
    return ctx.pool[np.asarray(chosen)]


def featprop(ctx, k, rng, **_):
    """FeatProp (Wu et al. 2019): k-means on propagated features, take the
    pool node nearest to each centroid."""
    F = ctx.Z_low[ctx.pool]
    km = MiniBatchKMeans(n_clusters=k, random_state=int(rng.integers(1 << 31)),
                         n_init=3, batch_size=4096).fit(F)
    d = ((F[:, None, :] - km.cluster_centers_[None]) ** 2).sum(-1) if len(F) * k < 2e7 else None
    chosen, used = [], set()
    for c in range(k):
        dc = d[:, c] if d is not None else ((F - km.cluster_centers_[c]) ** 2).sum(1)
        for j in np.argsort(dc):
            if j not in used:
                used.add(j)
                chosen.append(j)
                break
    return ctx.pool[np.asarray(chosen)]
