"""Test-set guarantees for landmark-only decoders (transductive bounds).

Setting: the node set V (n nodes) and all labels are fixed; the test set T
(u nodes) is drawn uniformly at random (or per class, for stratified splits),
and the pool is P = V \\ T (p nodes). A decoder that sees only the graph, the
features, the landmark set S and the landmark labels y_S (and randomness
independent of the split) produces, for every possible S, a fixed prediction
for every node. Then, with probability ≥ 1−δ over the split, SIMULTANEOUSLY for
all S with |S| = k (hence also for an S chosen using the pool labels):

    err_T(S) ≤ err_P(S) + Δ,
    Δ = (n/u) · sqrt( (u+1)/n · (ln C(n,k) + ln(1/δ) + extra) / (2p) ),

from Serfling's inequality for sampling without replacement, the identity
n·err_V = p·err_P + u·err_T, and a union bound over the C(n,k) landmark sets.
"""
from __future__ import annotations

import math


def log_binom(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def log_num_bases(m: int, r_max: int) -> float:
    """ln of the number of index sets I ⊆ [m] with 1 ≤ |I| ≤ r_max
    (bounded by r_max·ln(e·m/r_max) for r_max ≤ m)."""
    r_max = max(1, min(r_max, m))
    return r_max * math.log(math.e * m / r_max)


def transductive_slack(n: int, u: int, k: int, delta: float = 0.05, extra: float = 0.0) -> float:
    """Δ such that err_T ≤ err_P + Δ for all |S| = k, w.p. ≥ 1−δ (uniform split).
    ``extra`` adds ln-cardinality for additional hypothesis choices (e.g. a basis)."""
    p = n - u
    if u <= 0 or p <= 0:
        return float("inf")
    L = log_binom(n, k) + math.log(1.0 / delta) + extra
    return (n / u) * math.sqrt((u + 1) / n * L / (2.0 * p))


def stratified_slacks(class_sizes, test_sizes, n: int, k: int, delta: float = 0.05, extra: float = 0.0):
    """Per-class slacks Δ_c for a stratified split (T_c uniform within class c),
    with a union bound over classes (δ/C) and over all C(n,k) landmark sets."""
    C = len(class_sizes)
    out = []
    for n_c, u_c in zip(class_sizes, test_sizes):
        p_c = n_c - u_c
        if u_c <= 0 or p_c <= 0:
            out.append(float("inf"))
            continue
        L = log_binom(n, k) + math.log(C / delta) + extra
        out.append((n_c / u_c) * math.sqrt((u_c + 1) / n_c * L / (2.0 * p_c)))
    return out
