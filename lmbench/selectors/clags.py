"""C-LAGS: Certified, class-Balanced Label-Aware Greedy Selection (our method).

Selection (accuracy)
--------------------
Surrogate decoder: ridge regression on the multi-hop representation Z,
    W(S) = (Z_S^T Z_S + λI)^{-1} Z_S^T Y_S.
Class-balanced objective on the pool P (labels known to the selector):
    L_ω(S) = Σ_{v∈P} ω_v ||y_v − W(S)^T z_v||²,   ω_v = |P| / (C · n_{y_v}),
so every class contributes equally (fixes the rare-class blindness of the
unweighted objective on imbalanced data such as Questions / Tolokers).
balance="auto" (default) aligns the loss with the evaluation metric: balanced
weights when the metric is class-balanced (ROC-AUC, used on binary datasets),
unweighted when the metric is plain accuracy. Corollary 1 (unweighted) bounds
the error count, Corollary 2 (weighted) bounds the balanced error.
With G = Z_P^T Ω Z_P and H = Z_P^T Ω Y_P the exact rank-one formulas of plain
LAGS still hold:
    u = M z, d = 1 + z^T u, e = y − W^T z,  W' = W + u e^T / d,
    ΔL = 2 e^T (G W − H)^T u / d + (u^T G u) ||e||² / d².
Steps: one landmark per class (rarest first) → greedy → 1-swap local search.

Certificate (theory)
--------------------
Theorem (two-factor bound) holds for ANY landmark set S: with a label-aligned
basis U (U_P orthonormal) and residual E_P = Y_P − U_P U_P^T Y_P,
    ||Y_P − U_P U_S^+ Y_S||_F ≤ ||E_P||_F + ||U_S^+|| ||E_S||_F ≤ (1 + ||U_S^+||) ||E_P||_F,
    #misclassified pool nodes ≤ 2 (1 + ||U_S^+||)² ||E_P||_F².
C-LAGS computes this certificate a posteriori for its own S (logged in
ctx.diag). Optional guard tau: a swap is accepted only if the normalised
conditioning ν̃ = ||U_S^+|| sqrt(|S|/|P|) stays ≤ max(current ν̃, tau), so the
swap phase can never loosen the certificate beyond tau.

Place this file in  lmbench/selectors/clags.py  and register it in
lmbench/selectors/__init__.py  (see README in the reply).
"""
from __future__ import annotations

import numpy as np

from ..logging_utils import get_logger
from .design import _with_bias
from .spectral import candidate_basis, forward_select, orthonormalize_on, pinv_norm


class BalancedEngine:
    """Class-weighted version of the LAGS rank-one greedy engine."""

    def __init__(self, Z, y_vis, P, C, lam, balance):
        self.Z = _with_bias(Z)
        r = self.Z.shape[1]
        yP = y_vis[P]
        counts = np.bincount(yP, minlength=C).astype(float)
        w = len(P) / (C * np.maximum(counts[yP], 1.0)) if balance else np.ones(len(P))
        ZP = self.Z[P]
        Zw = ZP * w[:, None]
        Y = np.eye(C)[yP]
        self.G = ZP.T @ Zw
        self.H = Zw.T @ Y
        self.Y_norm = float((w[:, None] * Y).sum())
        self.M = np.eye(r) / lam
        self.W = np.zeros((r, C))
        self.y, self.C = y_vis, C

    def scores(self, cands):
        Zc = self.Z[cands]
        U = Zc @ self.M
        d = 1.0 + (Zc * U).sum(1)
        E = np.eye(self.C)[self.y[cands]] - Zc @ self.W
        R = self.G @ self.W - self.H
        delta = 2.0 * ((U @ R) * E).sum(1) / d + ((U @ self.G) * U).sum(1) * (E * E).sum(1) / d ** 2
        return delta, U, d, E

    def add(self, u, d, e):
        self.M -= np.outer(u, u) / d
        self.W += np.outer(u, e) / d

    def remove(self, v):
        z = self.Z[v]
        u = self.M @ z
        d = 1.0 - z @ u
        e = np.eye(self.C)[self.y[v]] - self.W.T @ z
        self.W -= np.outer(u, e) / d
        self.M += np.outer(u, u) / d

    def snapshot(self):
        return self.M.copy(), self.W.copy()

    def restore(self, snap):
        self.M, self.W = snap[0].copy(), snap[1].copy()

    def loss(self):
        W = self.W
        return self.Y_norm - 2 * float((W * self.H).sum()) + float((W * (self.G @ W)).sum())


def certificate_basis(ctx, k, rng, r0=64, hops=2, rho=0.9, beta=2.0, r_cap=256,
                      weight_features=False):
    """Label-aligned basis U (U_P orthonormal) used for the certificate.
    The candidate vectors are label-free (weight_features=False), which the
    test-set guarantee requires; only the choice of columns uses pool labels."""
    P = ctx.pool
    C = ctx.num_classes
    Yp = np.eye(C)[ctx.y_visible[P]]
    cache = ctx.__dict__.setdefault("_spectral_cache", {})
    pkey = (r0, hops, True, weight_features, len(P), int(P.sum()), int(P[:50].sum()))
    if ("basis",) + pkey not in cache:
        cand, kinds, freqs = candidate_basis(ctx, rng, r0, hops, True, True, weight_features)
        cache[("basis",) + pkey] = (cand, kinds, freqs, forward_select(cand[P], Yp, r_cap, rho))
    cand, _, _, (sel, hist) = cache[("basis",) + pkey]
    r = int(max(1, min(len(sel), np.floor(k / beta))))
    return orthonormalize_on(cand[:, sel[:r]], P), hist[r - 1], Yp


def clags(ctx, k, rng, lam=1.0, balance="auto", candidates=4000, min_per_class=1,
          swap_rounds=2, swap_candidates=1000, tau=None, certify=True,
          r0=64, hops=2, rho=0.9, beta=2.0, r_cap=256, **_):
    log = get_logger()
    P, yv, C = ctx.pool, ctx.y_visible, ctx.num_classes
    if balance == "auto":
        # metric-aligned weighting: balanced metric (ROC-AUC on binary data) ->
        # class-balanced loss; plain accuracy -> unweighted loss (Corollaries 1-2)
        balance = bool(ctx.is_binary)
    eng = BalancedEngine(ctx.Z, yv, P, C, lam, balance)
    available = np.ones(ctx.n, dtype=bool)
    in_pool = np.zeros(ctx.n, dtype=bool)
    in_pool[P] = True
    chosen = []

    U = None
    if certify or tau is not None:
        U, captured, Yp = certificate_basis(ctx, k, rng, r0, hops, rho, beta, r_cap)
    scale = np.sqrt(k / len(P))          # normalisation: ν̃ = ν · sqrt(|S|/|P|)

    def pick(mask):
        idx = np.flatnonzero(mask & available)
        if len(idx) == 0:
            return False
        if len(idx) > candidates:
            idx = rng.choice(idx, candidates, replace=False)
        delta, Uc, d, E = eng.scores(idx)
        j = int(np.argmin(delta))
        eng.add(Uc[j], d[j], E[j])
        chosen.append(int(idx[j]))
        available[idx[j]] = False
        return True

    # 1) class coverage, rarest class first
    if min_per_class > 0 and k >= min_per_class * C:
        counts = np.bincount(yv[P], minlength=C)
        for c in np.argsort(counts):
            for _ in range(min_per_class):
                pick(in_pool & (yv == c))
    # 2) greedy
    while len(chosen) < k and pick(in_pool):
        pass
    # 3) 1-swap local search (optionally guarded by the certificate)
    nu_cur = pinv_norm(U[np.asarray(chosen)]) * scale if tau is not None else None
    for _ in range(swap_rounds):
        improved = False
        for pos in rng.permutation(len(chosen)):
            v = chosen[pos]
            labels = yv[np.asarray(chosen)]
            same_cls_only = min_per_class > 0 and np.sum(labels == yv[v]) <= min_per_class
            before = eng.loss()
            snap = eng.snapshot()
            eng.remove(v)
            mask = in_pool & available & ((yv == yv[v]) if same_cls_only else True)
            idx = np.flatnonzero(mask)
            if len(idx) > swap_candidates:
                idx = rng.choice(idx, swap_candidates, replace=False)
            delta, Uc, d, E = eng.scores(idx)
            j = int(np.argmin(delta))
            ok = eng.loss() + delta[j] < before - 1e-9
            if ok and tau is not None:
                trial = chosen.copy()
                trial[pos] = int(idx[j])
                nu_new = pinv_norm(U[np.asarray(trial)]) * scale
                ok = nu_new <= max(nu_cur, tau) + 1e-12
                if ok:
                    nu_cur = nu_new
            if ok:
                eng.add(Uc[j], d[j], E[j])
                available[v], available[idx[j]] = True, False
                chosen[pos] = int(idx[j])
                improved = True
            else:
                eng.restore(snap)
        if not improved:
            break

    S = np.asarray(chosen)
    if U is not None:   # a-posteriori certificate (Theorem: two-factor bound)
        nu = pinv_norm(U[S])
        E_norm = float(np.sqrt(max((Yp ** 2).sum() * (1 - captured), 0.0)))
        # tighter bound: ||E_P|| + nu * ||E_S||  (E_S = residual on the landmarks)
        UP = U[P]
        pos = np.searchsorted(P, S)
        E_S = (Yp - UP @ (UP.T @ Yp))[pos]
        tight = E_norm + nu * float(np.linalg.norm(E_S))
        Yhat = U[P] @ np.linalg.lstsq(U[S], np.eye(C)[yv[S]], rcond=None)[0]
        ctx.diag = dict(cert_r=U.shape[1], cert_energy=round(float(captured), 4),
                        cert_nu=round(nu, 4), cert_nu_norm=round(nu * scale, 4),
                        cert_bound=round((1 + nu) * E_norm, 4),
                        cert_bound_tight=round(tight, 4),
                        cert_err=round(float(np.linalg.norm(Yp - Yhat)), 4),
                        cert_misclass_bound=round(min(2 * ((1 + nu) * E_norm) ** 2 / len(P), 1.0), 4),
                        minority_share=round(float(np.mean(yv[S] == np.argmin(np.bincount(yv[P], minlength=C)))), 4))
        log.info("   C-LAGS certificate: r=%d energy=%.3f nu~=%.2f bound=%.1f err=%.1f",
                 U.shape[1], captured, nu * scale, ctx.diag["cert_bound"], ctx.diag["cert_err"])
    return S
