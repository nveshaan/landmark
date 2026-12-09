"""Per-(dataset, feature_mode) context shared by selectors and decoders,
with on-disk caching of the expensive feature computations."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .data import GraphData
from .graph import (adjusted_homophily, decoder_features, edge_homophily,
                    multi_hop_representation, reduce_dim, spectral_features,
                    standardize, sym_norm)
from .logging_utils import get_logger


@dataclass
class Context:
    name: str
    mode: str
    A: sp.csr_matrix
    Ahat: sp.csr_matrix            # D^-1/2 (A+I) D^-1/2
    Z: np.ndarray                  # selector representation (n x r)
    Z_low: np.ndarray              # low-pass propagated features (FeatProp)
    X_dec: np.ndarray              # decoder input features
    X_base: np.ndarray             # standardised base features (reduced X or spectral)
    y: np.ndarray
    num_classes: int
    is_binary: bool
    homophily: float
    adj_homophily: float
    # split-dependent (set per seed)
    pool: np.ndarray = field(default=None)
    test: np.ndarray = field(default=None)
    y_visible: np.ndarray = field(default=None)  # labels selectors may use (-1 = hidden)

    @property
    def n(self) -> int:
        return self.y.shape[0]

    @property
    def degree(self) -> np.ndarray:
        return np.asarray(self.A.sum(1)).ravel()

    def set_split(self, pool: np.ndarray, test: np.ndarray, objective_nodes: str = "pool"):
        self.pool, self.test = pool, test
        yv = self.y.copy()
        if objective_nodes == "pool":
            yv[test] = -1          # selectors never see test labels
        self.y_visible = yv


def build_context(data: GraphData, mode: str, cfg: dict) -> Context:
    log = get_logger()
    fc = cfg["features"]
    cache = Path(cfg["results_dir"]) / "cache" / f"{data.name}__{mode}.npz"
    Ahat = sym_norm(data.A)
    f = np.load(cache) if cache.exists() else None
    if f is not None and "X_base" in f.files:
        Z, Z_low, X_dec, X_base = f["Z"], f["Z_low"], f["X_dec"], f["X_base"]
        log.info("loaded cached features %s", cache.name)
    else:
        log.info("computing features for %s / %s ...", data.name, mode)
        if mode == "original":
            base = reduce_dim(data.X, fc["svd_dim"])
            X_dec = decoder_features(data.X, fc["decoder_feature_dim"])
        elif mode == "structural":
            base = spectral_features(data.A, fc["spectral_dim"])
            X_dec = base
        else:
            raise ValueError(f"unknown feature mode {mode}")
        X_base = standardize(base)
        Z, Z_low = multi_hop_representation(X_base, Ahat, fc["hops"], fc["svd_dim"])
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, Z=Z, Z_low=Z_low, X_dec=X_dec, X_base=X_base)
        os.replace(tmp, cache)
    return Context(
        name=data.name, mode=mode, A=data.A, Ahat=Ahat, Z=Z, Z_low=Z_low, X_dec=X_dec, X_base=X_base,
        y=data.y, num_classes=data.num_classes, is_binary=data.is_binary,
        homophily=edge_homophily(data.A, data.y), adj_homophily=adjusted_homophily(data.A, data.y),
    )
