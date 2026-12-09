"""LASS: Label-Aligned Spectral Sampling (our method).

Step 1  Candidate basis vectors (no labels used):
          constant, r0 eigenvectors of the normalised adjacency from EACH end of
          the spectrum (low and high graph frequencies), and low/high-pass
          filtered features [X_w, ÂX_w, Â²X_w, (I−Â)X_w, (I−Â)²X_w], where X_w are
          the base features scaled by univariate (one-feature) logistic-
          regression relevance weights computed on pool labels.
Step 2  Label-aligned basis: greedy forward selection (OMP / forward regression)
          of r candidate vectors maximising the label energy they capture on
          the pool, ||P_U Y_P||^2, stopping at a fraction rho of ||Y_P||^2 or at
          r_max = floor(k / beta). U is then orthonormalised on the pool rows.
Step 3  Seeding: Q-DEIM (column-pivoted QR of U_P^T) picks r landmarks making
          U_S well-conditioned (small ||U_S^+||), then class coverage.
Step 4  Refinement: label-aware greedy + 1-swap (the LAGS engine) in basis U for
          the remaining k − |seeds| landmarks; seeds are frozen. Adding rows can
          only decrease ||U_S^+||, so the reconstruction bound of Step 3 still
          holds for the final set.

Diagnostics written to ctx.diag: r, captured energy, ||U_S^+|| for seeds and the
final set, the bound (1+||U_S^+||)·||E_P||, and the realised error of the
reference spectral decoder Ŷ = U U_S^+ Y_S on the pool.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import qr as scipy_qr
from scipy.sparse.linalg import eigsh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from ..graph import sym_norm
from ..logging_utils import get_logger
from .design import _greedy


# ------------------------------------------------------------------ step 1
def graph_eigvecs(ctx, r0: int):
    """Eigenpairs of D^-1/2 A D^-1/2 from both spectrum ends (cached on ctx)."""
    cache = ctx.__dict__.setdefault("_spectral_cache", {})
    if r0 in cache:
        return cache[r0]
    k = max(1, min(r0, (ctx.n - 2) // 2))
    S = sym_norm(ctx.A, self_loops=False).astype(np.float64)
    v1, V1 = eigsh(S, k=k, which="LA", tol=1e-5, maxiter=20000)
    v2, V2 = eigsh(S, k=k, which="SA", tol=1e-5, maxiter=20000)
    cache[r0] = (np.concatenate([v1, v2]), np.hstack([V1, V2]))
    return cache[r0]


def feature_weights(X, y, idx, rng, max_n=5000):
    """Relevance of each feature = log-loss reduction of a one-feature logistic
    regression over the class-prior baseline (normalised to max 1)."""
    if len(idx) > max_n:
        idx = rng.choice(idx, max_n, replace=False)
    yy = y[idx]
    classes = np.unique(yy)
    if len(classes) < 2:
        return np.ones(X.shape[1])
    prior = np.bincount(yy, minlength=classes.max() + 1)[classes] / len(yy)
    ll0 = log_loss(yy, np.tile(prior, (len(yy), 1)), labels=classes)
    w = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        lr = LogisticRegression(max_iter=200).fit(X[idx, j:j + 1], yy)
        w[j] = max(ll0 - log_loss(yy, lr.predict_proba(X[idx, j:j + 1]), labels=classes), 0.0)
    return w / w.max() if w.max() > 0 else np.ones_like(w)


def candidate_basis(ctx, rng, r0=64, hops=2, use_graph=True, use_features=True,
                    weight_features=True):
    cols, kinds, freqs = [np.ones((ctx.n, 1))], ["const"], [np.nan]
    if use_graph:
        vals, V = graph_eigvecs(ctx, r0)
        cols.append(V)
        kinds += ["eig"] * V.shape[1]
        freqs += list(vals)
    if use_features:
        X = ctx.X_base.astype(np.float64)
        if weight_features:
            vis = np.flatnonzero(ctx.y_visible >= 0)
            w = feature_weights(X, ctx.y_visible, vis, rng)
            X = X[:, w > 0] * np.sqrt(w[w > 0])
        low = high = X
        blocks = [X]
        for _ in range(hops):
            low = ctx.Ahat @ low
            high = high - ctx.Ahat @ high
            blocks += [low, high]
        F = np.hstack(blocks)
        cols.append(F)
        kinds += ["feat"] * F.shape[1]
        freqs += [np.nan] * F.shape[1]
    return np.hstack(cols), np.array(kinds), np.array(freqs)


# ------------------------------------------------------------------ step 2
def forward_select(Cp: np.ndarray, Yp: np.ndarray, r_max: int, rho: float):
    """Forward regression / OMP over columns of Cp to capture the energy of Yp.
    Greedy, so the path for a smaller r_max is a prefix of this one.
    Returns selected column indices and the captured energy after each step."""
    Cres = Cp.copy()
    R = Yp.astype(np.float64).copy()
    total = float((R ** 2).sum())
    n0 = (Cp ** 2).sum(0) + 1e-30
    sel, hist = [], []
    for _ in range(r_max):
        n2 = (Cres ** 2).sum(0)
        ok = n2 > 1e-8 * n0              # skip (numerically) dependent columns
        if not ok.any():
            break
        gain = np.where(ok, ((Cres.T @ R) ** 2).sum(1) / np.maximum(n2, 1e-30), -np.inf)
        j = int(np.argmax(gain))
        if gain[j] <= 1e-12 * total:
            break
        q = Cres[:, j] / np.sqrt(n2[j])
        R -= np.outer(q, q @ R)
        Cres -= np.outer(q, q @ Cres)
        sel.append(j)
        hist.append(1.0 - float((R ** 2).sum()) / total)
        if hist[-1] >= rho:
            break
    return sel, hist


def orthonormalize_on(Ufull: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Return U = Ufull T such that U[rows] has orthonormal columns."""
    _, Rm = np.linalg.qr(Ufull[rows])
    return np.linalg.solve(Rm.T, Ufull.T).T


# ------------------------------------------------------------------ step 3
def qdeim(UP: np.ndarray, r: int) -> np.ndarray:
    """Q-DEIM (Drmač & Gugercin 2016): first r pivots of a column-pivoted QR of U_P^T."""
    _, _, piv = scipy_qr(UP.T, pivoting=True, mode="economic")
    return piv[:r]


def pinv_norm(US: np.ndarray) -> float:
    s = np.linalg.svd(US, compute_uv=False)
    return float(1.0 / s[-1]) if s[-1] > 1e-12 else float("inf")


# ------------------------------------------------------------------ LASS
def _lass(ctx, k, rng, *, r0=64, rho=0.9, beta=2.0, r_cap=256, hops=2, lam=1.0,
          candidates=4000, min_per_class=1, swap_rounds=2, swap_candidates=1000,
          use_features=True, weight_features=True, label_energy=True, refine=True,
          refine_repr="Z", freeze_seeds=True, **_):
    log = get_logger()
    P = ctx.pool
    yv = ctx.y_visible
    C = ctx.num_classes
    Yp = np.eye(C)[yv[P]]
    r_max = int(max(1, min(r_cap, np.floor(k / beta))))

    cache = ctx.__dict__.setdefault("_spectral_cache", {})
    pkey = (r0, hops, use_features, weight_features, len(P), int(P.sum()), int(P[:50].sum()))
    if ("basis",) + pkey not in cache:
        cand, kinds, freqs = candidate_basis(ctx, rng, r0, hops, True, use_features, weight_features)
        path = forward_select(cand[P], Yp, r_cap, rho) if label_energy else None
        cache[("basis",) + pkey] = (cand, kinds, freqs, path)
    cand, kinds, freqs, path = cache[("basis",) + pkey]
    if label_energy:
        sel, hist = path[0][:r_max], path[1][:r_max]
        captured = hist[-1]
    else:  # ablation: fixed low-frequency basis (constant + top eigenvectors)
        order = np.flatnonzero(kinds == "eig")
        order = order[np.argsort(-freqs[order])]
        sel = [0] + list(order[: r_max - 1])
        captured = float("nan")
    U = orthonormalize_on(cand[:, sel], P)
    r = U.shape[1]
    if not label_energy:
        Q = U[P]
        captured = float(((Q.T @ Yp) ** 2).sum() / (Yp ** 2).sum())

    seeds = P[qdeim(U[P], r)]
    # refinement representation: any choice keeps the bound (seeds are frozen)
    Zref = {"U": U, "Z": ctx.Z, "UZ": np.hstack([U * np.sqrt(len(P)), ctx.Z])}[refine_repr]
    nu_seed = pinv_norm(U[seeds])
    # guarded swaps: a swap is accepted only if the certificate does not degrade
    guard = None if freeze_seeds else (lambda S_: pinv_norm(U[np.asarray(S_)]) <= nu_seed * (1 + 1e-9))
    S = _greedy(ctx, k, rng, lam, candidates, label_aware=refine,
                min_per_class=min_per_class if refine else 0, objective_nodes="pool",
                swap_rounds=swap_rounds if refine else 0, swap_candidates=swap_candidates,
                Z=Zref, init=list(seeds), freeze_init=freeze_seeds, accept_fn=guard)

    # diagnostics: Theorem 1 on the pool
    E_norm = float(np.sqrt(max((Yp ** 2).sum() * (1 - captured), 0.0)))
    nu_final = pinv_norm(U[S])
    Yhat = U[P] @ np.linalg.lstsq(U[S], np.eye(C)[yv[S]], rcond=None)[0]
    err = float(np.linalg.norm(Yp - Yhat))
    mis = float(np.mean(Yhat.argmax(1) != yv[P]))
    ctx.diag = dict(lass_r=r, lass_energy=round(captured, 4),
                    lass_n_eig=int(np.sum(kinds[sel] == "eig")),
                    lass_n_feat=int(np.sum(kinds[sel] == "feat")),
                    lass_nu_seed=round(nu_seed, 4), lass_nu_final=round(nu_final, 4),
                    lass_bound=round((1 + nu_final) * E_norm, 4), lass_err=round(err, 4),
                    lass_misclass_bound=round(min(2 * ((1 + nu_final) * E_norm) ** 2 / len(P), 1.0), 4),
                    lass_misclass_pool=round(mis, 4))
    log.info("   LASS r=%d (eig %d, feat %d) energy=%.3f ||U_S^+|| seed=%.2f final=%.2f "
             "| bound %.2f >= err %.2f", r, ctx.diag["lass_n_eig"], ctx.diag["lass_n_feat"],
             captured, nu_seed, nu_final, ctx.diag["lass_bound"], err)
    return S


def lass(ctx, k, rng, **params):
    return _lass(ctx, k, rng, **params)


def lass_noref(ctx, k, rng, **params):
    """Ablation: steps 1–3, remaining slots filled label-agnostically (V-opt in U)."""
    return _lass(ctx, k, rng, **dict(params, refine=False))


def lass_lowfreq(ctx, k, rng, **params):
    """Ablation: fixed low-frequency eigenbasis (no label-energy selection, no features)."""
    return _lass(ctx, k, rng, **dict(params, label_energy=False, use_features=False))
