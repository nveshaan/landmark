"""Graph utilities: normalisation, homophily, propagated / spectral features."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.extmath import randomized_svd


def sym_norm(A: sp.csr_matrix, self_loops: bool = True) -> sp.csr_matrix:
    """D^{-1/2} (A + I) D^{-1/2}."""
    if self_loops:
        A = A + sp.eye(A.shape[0], dtype=A.dtype, format="csr")
    deg = np.asarray(A.sum(1)).ravel()
    dinv = np.where(deg > 0, deg ** -0.5, 0.0).astype(np.float32)
    D = sp.diags(dinv)
    return (D @ A @ D).tocsr().astype(np.float32)


def edge_homophily(A: sp.csr_matrix, y: np.ndarray) -> float:
    coo = sp.triu(A, k=1).tocoo()
    return float(np.mean(y[coo.row] == y[coo.col])) if coo.nnz else float("nan")


def adjusted_homophily(A: sp.csr_matrix, y: np.ndarray) -> float:
    """Platonov et al. (2023): edge homophily corrected for class-degree balance."""
    h = edge_homophily(A, y)
    deg = np.asarray(A.sum(1)).ravel()
    C = int(y.max()) + 1
    p = np.bincount(y, weights=deg, minlength=C) / max(deg.sum(), 1)
    s = float(np.sum(p ** 2))
    return (h - s) / (1 - s) if s < 1 else float("nan")


def reduce_dim(X: sp.csr_matrix | np.ndarray, dim: int, seed: int = 0) -> np.ndarray:
    """Truncated SVD if X is wider than ``dim``; otherwise a dense copy."""
    if X.shape[1] > dim:
        return TruncatedSVD(dim, random_state=seed).fit_transform(X).astype(np.float32)
    return (X.toarray() if sp.issparse(X) else np.asarray(X)).astype(np.float32)


def decoder_features(X: sp.csr_matrix, cap: int, seed: int = 0) -> np.ndarray:
    """Decoder input. Non-negative (bag-of-words style) features are row-L1
    normalised as in standard GNN pipelines; others are column-standardised.
    Inputs wider than ``cap`` are reduced by truncated SVD (variance kept)."""
    if X.shape[1] > cap:
        Z = TruncatedSVD(cap, random_state=seed).fit_transform(X)
        return (Z / (Z.std() + 1e-8)).astype(np.float32)
    D = X.toarray().astype(np.float32)
    if D.min() >= 0:
        s = D.sum(1, keepdims=True)
        return D / np.where(s > 0, s, 1.0)
    return standardize(D)


def standardize(Z: np.ndarray) -> np.ndarray:
    mu = Z.mean(0, keepdims=True)
    sd = Z.std(0, keepdims=True)
    return ((Z - mu) / np.where(sd > 1e-8, sd, 1.0)).astype(np.float32)


def multi_hop_representation(X0: np.ndarray, Ahat: sp.csr_matrix, hops: int, dim: int,
                             seed: int = 0):
    """Z = PCA_dim( [X, ÂX, …, Â^h X, (I-Â)X, …, (I-Â)^h X] ).

    Low-pass blocks capture homophily, high-pass blocks capture heterophily.
    Returns (Z, Z_lowpass) where Z_lowpass = Â^h X (used by FeatProp)."""
    blocks = [X0]
    low, high = X0, X0
    for _ in range(hops):
        low = Ahat @ low
        high = high - Ahat @ high
        blocks += [low, high]
    big = standardize(np.hstack(blocks))
    k = min(dim, big.shape[1] - 1, big.shape[0] - 1)
    U, S, _ = randomized_svd(big, k, random_state=seed)
    return (U * S).astype(np.float32), standardize(low)


def spectral_features(A: sp.csr_matrix, k: int) -> np.ndarray:
    """Feature-scarce representation: eigenvectors from both ends of the
    spectrum of the normalised adjacency (low and high graph frequencies) +
    log-degree."""
    n = A.shape[0]
    k = max(1, min(k, (n - 2) // 2))
    Ahat = sym_norm(A, self_loops=False).astype(np.float64)
    _, v_top = eigsh(Ahat, k=k, which="LA", tol=1e-4, maxiter=5000)
    _, v_bot = eigsh(Ahat, k=k, which="SA", tol=1e-4, maxiter=5000)
    logdeg = np.log1p(np.asarray(A.sum(1)).ravel())[:, None]
    return standardize(np.hstack([v_top, v_bot, logdeg]).astype(np.float32))


def pagerank(A: sp.csr_matrix, alpha: float = 0.85, iters: int = 100) -> np.ndarray:
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    P = sp.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)) @ A
    r = np.full(n, 1.0 / n)
    dangling = deg == 0
    for _ in range(iters):
        r = alpha * (P.T @ r + r[dangling].sum() / n) + (1 - alpha) / n
    return r
