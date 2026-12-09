"""Optimal-design selectors and our method, LAGS.

LAGS (Label-Aware Greedy Selection)
-----------------------------------
Surrogate decoder: ridge regression on the multi-hop representation Z,
    W(S) = (Z_S^T Z_S + λI)^{-1} Z_S^T Y_S.
Objective (labels of the objective nodes P are known to the publisher):
    L(S) = || Y_P − Z_P W(S) ||_F^2.
Greedy: add the node with the most negative ΔL. With M = (Z_S^T Z_S + λI)^{-1},
G = Z_P^T Z_P, H = Z_P^T Y_P and R = G W − H, adding node v (row z, label e_y) gives
    u = M z,  d = 1 + z^T u,  e = y − W^T z,
    W' = W + u e^T / d                       (rank-one update)
    ΔL = 2 e^T R^T u / d + (u^T G u) ||e||^2 / d^2.
Each candidate costs O(r^2 + rC); all candidates are scored in one vectorised
pass. Removing a node is the mirror update with d' = 1 − z^T u and
W' = W − u e^T / d', which enables a cheap 1-swap local search after greedy
(swap_rounds > 0): each landmark is tentatively removed and replaced by the
best candidate if that lowers L. Setting label_aware=False gives the label-agnostic V-optimal design
objective tr(G M) with Δ = −u^T G u / d (baseline "vopt").
"""
from __future__ import annotations

import numpy as np


def _with_bias(Z: np.ndarray) -> np.ndarray:
    return np.hstack([Z, np.ones((Z.shape[0], 1), dtype=Z.dtype)]).astype(np.float64)


def leverage(ctx, k, rng, **_):
    """Top-k statistical leverage scores of Z restricted to the pool."""
    Z = _with_bias(ctx.Z[ctx.pool])
    U, _, _ = np.linalg.svd(Z, full_matrices=False)
    lev = (U ** 2).sum(1) + 1e-12 * rng.random(len(U))
    return ctx.pool[np.argsort(-lev)[:k]]


class GreedyDesign:
    """Shared engine for LAGS (label-aware) and V-optimal (label-agnostic)."""

    def __init__(self, ctx, lam: float, label_aware: bool, objective_nodes: str, Z=None):
        self.Z = _with_bias(ctx.Z if Z is None else Z)
        r = self.Z.shape[1]
        self.C = ctx.num_classes
        self.label_aware = label_aware
        yv = ctx.y_visible
        P = np.flatnonzero(yv >= 0) if objective_nodes == "pool" else np.arange(ctx.n)
        ZP = self.Z[P]
        self.G = ZP.T @ ZP
        self.M = np.eye(r) / lam
        self.W = np.zeros((r, self.C))
        self.y = yv
        if label_aware:
            YP = np.eye(self.C)[yv[P]]
            self.H = ZP.T @ YP
            self.Y_norm = float((YP ** 2).sum())

    def scores(self, cands: np.ndarray):
        Zc = self.Z[cands]
        U = Zc @ self.M
        d = 1.0 + (Zc * U).sum(1)
        if not self.label_aware:
            return -((U @ self.G) * U).sum(1) / d, U, d, None
        Yc = np.eye(self.C)[self.y[cands]]
        E = Yc - Zc @ self.W
        R = self.G @ self.W - self.H
        delta = 2.0 * ((U @ R) * E).sum(1) / d + ((U @ self.G) * U).sum(1) * (E * E).sum(1) / d ** 2
        return delta, U, d, E

    def add(self, u, d, e):
        self.M -= np.outer(u, u) / d
        if self.label_aware:
            self.W += np.outer(u, e) / d

    def remove(self, v: int):
        z = self.Z[v]
        u = self.M @ z
        d = 1.0 - z @ u
        if self.label_aware:
            e = np.eye(self.C)[self.y[v]] - self.W.T @ z
            self.W -= np.outer(u, e) / d
        self.M += np.outer(u, u) / d

    def snapshot(self):
        return self.M.copy(), self.W.copy()

    def restore(self, snap):
        self.M, self.W = snap[0].copy(), snap[1].copy()

    def loss(self) -> float:
        """Current surrogate loss ||Y_P - Z_P W||^2 (label-aware only)."""
        W = self.W
        return self.Y_norm - 2 * float((W * self.H).sum()) + float((W * (self.G @ W)).sum())


def _greedy(ctx, k, rng, lam, candidates, label_aware, min_per_class=0,
            objective_nodes="pool", swap_rounds=0, swap_candidates=1000, Z=None, init=None, freeze_init=True,
            accept_fn=None):
    """Greedy design on representation Z (default ctx.Z). Nodes in ``init`` are
    added first and, if freeze_init, never swapped out. ``accept_fn(chosen)``
    can veto a swap (used by LASS to keep its conditioning certificate)."""
    eng = GreedyDesign(ctx, lam, label_aware, objective_nodes, Z)
    available = np.ones(ctx.n, dtype=bool)
    in_pool = np.zeros(ctx.n, dtype=bool)
    in_pool[ctx.pool] = True
    chosen = []
    frozen = set()
    for v in (init if init is not None else []):
        _, U, d, E = eng.scores(np.array([v]))
        eng.add(U[0], d[0], None if E is None else E[0])
        chosen.append(int(v))
        available[v] = False
        if freeze_init:
            frozen.add(int(v))

    def pick(cand_mask):
        idx = np.flatnonzero(cand_mask & available)
        if len(idx) == 0:
            return False
        if len(idx) > candidates:
            idx = rng.choice(idx, candidates, replace=False)
        delta, U, d, E = eng.scores(idx)
        j = int(np.argmin(delta))
        eng.add(U[j], d[j], None if E is None else E[j])
        chosen.append(idx[j])
        available[idx[j]] = False
        return True

    # phase 1 (optional): guarantee class coverage, rarest classes first
    if label_aware and min_per_class > 0 and k >= min_per_class * ctx.num_classes:
        yv = ctx.y_visible
        counts = np.bincount(yv[ctx.pool][yv[ctx.pool] >= 0], minlength=ctx.num_classes)
        have = np.bincount(yv[np.asarray(chosen, dtype=int)], minlength=ctx.num_classes) \
            if chosen else np.zeros(ctx.num_classes, dtype=int)
        for c in np.argsort(counts):
            for _ in range(max(min_per_class - have[c], 0)):
                if len(chosen) < k:
                    pick(in_pool & (yv == c))
    # phase 2: unconstrained greedy
    while len(chosen) < k:
        if not pick(in_pool):
            break
    # phase 3 (optional, label-aware): 1-swap local search on the surrogate
    if label_aware and swap_rounds > 0:
        yv = ctx.y_visible
        for _ in range(swap_rounds):
            improved = False
            for pos in rng.permutation(len(chosen)):
                v = chosen[pos]
                if v in frozen:
                    continue
                # keep class coverage: a class's last landmark may only be swapped within its class
                sel_labels = yv[np.asarray(chosen)]
                same_cls_only = min_per_class > 0 and np.sum(sel_labels == yv[v]) <= min_per_class
                before = eng.loss()
                snap = eng.snapshot()
                eng.remove(v)
                mask = in_pool & available & ((yv == yv[v]) if same_cls_only else True)
                idx = np.flatnonzero(mask)
                if len(idx) > swap_candidates:
                    idx = rng.choice(idx, swap_candidates, replace=False)
                delta, U, d, E = eng.scores(idx)
                j = int(np.argmin(delta))
                trial = chosen.copy()
                trial[pos] = idx[j]
                if eng.loss() + delta[j] < before - 1e-9 and (accept_fn is None or accept_fn(trial)):
                    eng.add(U[j], d[j], E[j])
                    available[v], available[idx[j]] = True, False
                    chosen[pos] = idx[j]
                    improved = True
                else:
                    eng.restore(snap)
            if not improved:
                break
    return np.asarray(chosen)


def lags(ctx, k, rng, lam=1.0, candidates=4000, min_per_class=1, objective_nodes="pool",
         swap_rounds=2, swap_candidates=1000, **_):
    return _greedy(ctx, k, rng, lam, candidates, True, min_per_class, objective_nodes,
                   swap_rounds, swap_candidates)


def lags_noswap(ctx, k, rng, **params):
    """Ablation: greedy only."""
    return lags(ctx, k, rng, **dict(params, swap_rounds=0))



def vopt(ctx, k, rng, lam=1.0, candidates=4000, **_):
    """Label-agnostic V-optimal design (Ji & Han 2012 style) on Z, greedy."""
    return _greedy(ctx, k, rng, lam, candidates, False)
