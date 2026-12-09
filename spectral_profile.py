"""Spectral label profile: where in the graph spectrum do the labels live?

For each dataset, computes r0 eigenvectors of D^-1/2 A D^-1/2 from each end of
the spectrum and plots the fraction of (centred) one-hot label energy carried by
each eigenvector against its eigenvalue. Homophilous labels concentrate near +1
(smooth); heterophilous labels show mass near −1 or spread out.
Output: <results_dir>/summary/spectral_profile.png and spectral_profile.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lmbench.config import load_config
from lmbench.context import build_context
from lmbench.data import load_dataset
from lmbench.logging_utils import setup_logging
from lmbench.selectors.spectral import graph_eigvecs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--r0", type=int, default=64)
    a = ap.parse_args()
    cfg = load_config(a.config, {"datasets": a.datasets})
    log = setup_logging(cfg["results_dir"], "profile")
    rows = []
    for name in cfg["datasets"]:
        ctx = build_context(load_dataset(name, cfg), "original", cfg)
        vals, V = graph_eigvecs(ctx, a.r0)
        Y = np.eye(ctx.num_classes)[ctx.y]
        Y = Y - Y.mean(0)                      # remove the trivial constant part
        energy = ((V.T @ Y) ** 2).sum(1) / (Y ** 2).sum()
        for lam, e in zip(vals, energy):
            rows.append(dict(dataset=name, eigenvalue=lam, energy=e))
        low, high = energy[vals > 0].sum(), energy[vals < 0].sum()
        log.info("%-16s energy in top-%d (low freq) %.3f | bottom-%d (high freq) %.3f | adj. homophily %.3f",
                 name, a.r0, low, a.r0, high, ctx.adj_homophily)
    df = pd.DataFrame(rows)
    out = Path(cfg["results_dir"]) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "spectral_profile.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(df.dataset.unique())
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.6), squeeze=False)
    for ax, name in zip(axes[0], names):
        g = df[df.dataset == name]
        ax.vlines(g.eigenvalue, 0, g.energy, lw=1.2)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("eigenvalue of $D^{-1/2}AD^{-1/2}$", fontsize=8)
        ax.set_xlim(-1.05, 1.05)
    axes[0][0].set_ylabel("label energy fraction", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "spectral_profile.png", dpi=200)
    log.info("wrote %s", out / "spectral_profile.png")


if __name__ == "__main__":
    main()
