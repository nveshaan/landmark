"""Configuration loading: YAML file merged over built-in defaults."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "data_root": "data",
    "results_dir": "results",
    "device": "mps",           # mps | cuda | cpu | auto
    "num_threads": 0,          # 0 = leave torch default
    "continue_on_error": True,
    "datasets": ["cora", "roman-empire"],
    "feature_modes": ["original"],   # original | structural (feature-scarce)
    "seeds": [0, 1, 2],
    "test_fraction": 0.3,
    "budget_multipliers": [1, 2, 5, 10, 20],   # k = multiplier * num_classes
    "include_full_pool_ceiling": True,
    "guarantee_delta": 0.05,   # confidence for the logged test-error bounds
    "selectors": ["random", "stratified", "degree", "pagerank", "kcenter",
                  "featprop", "leverage", "vopt", "el2n_easy", "lags", "lass",
                  "lass_noref", "lass_lowfreq", "clags"],
    "decoders": ["mlp", "gcn", "gprgnn"],
    "features": {
        "hops": 2,              # propagation hops for the selector representation Z
        "svd_dim": 64,          # dimension of Z
        "decoder_feature_dim": 2048,  # wider inputs are reduced by truncated SVD
        "spectral_dim": 32,     # eigenvectors per spectrum end in structural mode
    },
    "selector_params": {
        "lags": {"lam": 1.0, "candidates": 4000, "min_per_class": 1,
                 "objective_nodes": "pool", "swap_rounds": 2, "swap_candidates": 1000},
        "lags_noswap": {"lam": 1.0, "candidates": 4000, "min_per_class": 1,
                        "objective_nodes": "pool"},
        "vopt": {"lam": 1.0, "candidates": 4000},
        "lass": {"r0": 64, "rho": 0.9, "beta": 2.0, "r_cap": 256, "hops": 2, "lam": 1.0,
                 "candidates": 4000, "min_per_class": 1, "swap_rounds": 2,
                 "swap_candidates": 1000},
        "clags": {"lam": 1.0, "balance": "auto", "candidates": 4000, "min_per_class": 1,
                  "swap_rounds": 2, "swap_candidates": 1000, "certify": True},
        "el2n_easy": {"epochs": 20, "repeats": 3, "per_class": True},
        "el2n_hard": {"epochs": 20, "repeats": 3, "per_class": True},
        "pagerank": {"alpha": 0.85, "iters": 100},
    },
    "decoder_params": {
        "hidden": 64, "dropout": 0.5, "lr": 0.01, "weight_decay": 5e-4,
        "epochs": 200, "gpr_K": 10, "gpr_alpha": 0.1,
        "lp_alpha": 0.9, "lp_iters": 50,
    },
    "synthetic": {"n": 3000, "num_classes": 5, "feat_dim": 50,
                  "avg_degree": 4, "feature_signal": 0.3},
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], val)
        else:
            out[key] = val
    return out


def load_config(path: str | None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as fh:
            cfg = _merge(cfg, yaml.safe_load(fh) or {})
    if overrides:
        cfg = _merge(cfg, {k: v for k, v in overrides.items() if v is not None})
    for key in ("data_root", "results_dir"):
        cfg[key] = str(Path(cfg[key]).expanduser())
    return cfg
