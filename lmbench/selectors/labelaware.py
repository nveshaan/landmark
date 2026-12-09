"""Label-aware data-pruning baselines (EL2N, Paul et al. 2021).

A softmax-regression probe on Z is trained on all visible labels; each node's
EL2N score is ||softmax(f(z)) − onehot(y)||_2, averaged over repeats.
"easy" keeps the lowest scores (better at very small budgets, Sorscher et al.
2022); "hard" keeps the highest. per_class=True balances classes."""
from __future__ import annotations

import numpy as np
import torch


def _el2n_scores(ctx, rng, epochs, repeats):
    vis = np.flatnonzero(ctx.y_visible >= 0)
    Z = torch.tensor(ctx.Z, dtype=torch.float32)
    y = torch.tensor(ctx.y_visible[vis])
    scores = np.zeros(ctx.n)
    for _ in range(repeats):
        torch.manual_seed(int(rng.integers(1 << 31)))
        lin = torch.nn.Linear(Z.shape[1], ctx.num_classes)
        opt = torch.optim.Adam(lin.parameters(), lr=0.01)
        for _ in range(epochs):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(lin(Z[vis]), y).backward()
            opt.step()
        with torch.no_grad():
            p = torch.softmax(lin(Z), 1).numpy()
        onehot = np.zeros_like(p)
        ok = ctx.y_visible >= 0
        onehot[np.flatnonzero(ok), ctx.y_visible[ok]] = 1.0
        scores += np.linalg.norm(p - onehot, axis=1)
    return scores / repeats


def _select(ctx, k, rng, epochs, repeats, per_class, easy):
    s = _el2n_scores(ctx, rng, epochs, repeats)
    s = s if easy else -s
    pool = ctx.pool
    if not per_class:
        return pool[np.argsort(s[pool])[:k]]
    yv = ctx.y_visible[pool]
    classes = [c for c in np.unique(yv) if c >= 0]
    ranked = {c: pool[yv == c][np.argsort(s[pool[yv == c]])] for c in classes}
    chosen, i = [], 0
    while len(chosen) < k:
        added = False
        for c in classes:
            if i < len(ranked[c]) and len(chosen) < k:
                chosen.append(ranked[c][i])
                added = True
        if not added:
            break
        i += 1
    return np.asarray(chosen)


def el2n_easy(ctx, k, rng, epochs=20, repeats=3, per_class=True, **_):
    return _select(ctx, k, rng, epochs, repeats, per_class, easy=True)


def el2n_hard(ctx, k, rng, epochs=20, repeats=3, per_class=True, **_):
    return _select(ctx, k, rng, epochs, repeats, per_class, easy=False)
