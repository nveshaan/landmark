"""Validation: greedy (LAGS) vs the exact optimum of the surrogate objective on
small graphs, by exhaustive search over all k-subsets of a small pool.

Reports the approximation ratio  (L(∅) − L(S_greedy)) / (L(∅) − L(S*)),
i.e. the fraction of the best achievable loss reduction that greedy attains.
"""
import argparse
import itertools

import numpy as np

from lmbench.context import Context
from lmbench.data import _clean_adj, make_csbm
from lmbench.graph import multi_hop_representation, standardize, sym_norm
from lmbench.selectors.design import GreedyDesign, _greedy


def surrogate_loss(ctx, S, lam):
    eng = GreedyDesign(ctx, lam, True, "pool")
    for v in S:
        _, U, d, E = eng.scores(np.array([v]))
        eng.add(U[0], d[0], E[0])
    return eng.loss()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instances", type=int, default=20)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--pool", type=int, default=22)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--dim", type=int, default=8)
    a = ap.parse_args()

    ratios = []
    for h in (0.8, 0.1):
        for inst in range(a.instances):
            X, y, r, c = make_csbm(h, a.n, 3, 10, 4, 0.6, seed=inst)
            y = np.asarray(y)
            A = _clean_adj(r, c, a.n)
            Ahat = sym_norm(A)
            Z, Zl = multi_hop_representation(standardize(X.toarray()), Ahat, 2, a.dim)
            ctx = Context("tiny", "original", A, Ahat, Z, Zl, Z, Z, y, 3, False, 0, 0)
            rng = np.random.default_rng(inst)
            pool = np.sort(rng.choice(a.n, a.pool, replace=False))
            test = np.setdiff1d(np.arange(a.n), pool)
            ctx.set_split(pool, test, "pool")
            base = surrogate_loss(ctx, [], a.lam)
            best = min(surrogate_loss(ctx, S, a.lam) for S in itertools.combinations(pool, a.k))
            row = []
            for swaps in (0, 5):
                g = _greedy(ctx, a.k, rng, a.lam, 10 ** 9, True, 0, "pool", swaps, 10 ** 9)
                lg = surrogate_loss(ctx, g, a.lam)
                row.append((base - lg) / max(base - best, 1e-12))
            ratios.append(row)
            print(f"h={h} inst={inst:2d}  ratio greedy={row[0]:.4f}  greedy+swap={row[1]:.4f}")
    R = np.array(ratios)
    for j, name in enumerate(("greedy", "greedy+swap")):
        print(f"{name:12s} mean {R[:, j].mean():.4f} | min {R[:, j].min():.4f} | "
              f"exact optimum in {np.mean(R[:, j] > 1 - 1e-9) * 100:.0f}% of instances")


if __name__ == "__main__":
    main()
