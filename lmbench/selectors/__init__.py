"""Landmark selectors. Each selector has the signature

    select(ctx: Context, k: int, rng: np.random.Generator, **params) -> np.ndarray

and must return ``k`` distinct node indices drawn from ``ctx.pool``. Selectors
may only read labels through ``ctx.y_visible`` (test labels are hidden).

To add a baseline: write a function and register it in SELECTORS.
Our method is LASS (selectors/spectral.py); LAGS (selectors/design.py) is the
earlier greedy variant, also used as LASS's refinement engine.
"""
from .simple import degree, pagerank_sel, random_sel, stratified
from .coreset import featprop, kcenter
from .design import lags, lags_noswap, leverage, vopt
from .labelaware import el2n_easy, el2n_hard
from .spectral import lass, lass_lowfreq, lass_noref
from .clags import clags

SELECTORS = {
    # structure / feature heuristics (label-agnostic)
    "random": random_sel,
    "degree": degree,
    "pagerank": pagerank_sel,
    "kcenter": kcenter,
    "featprop": featprop,
    # optimal design / sampling (label-agnostic)
    "leverage": leverage,
    "vopt": vopt,
    # label-aware baselines
    "stratified": stratified,
    "el2n_easy": el2n_easy,
    "el2n_hard": el2n_hard,
    # earlier variant (greedy on the multi-hop representation), kept as a baseline
    "lags": lags,
    "lags_noswap": lags_noswap,
    # ours: LASS + ablations
    "lass": lass,
    "lass_noref": lass_noref,
    "lass_lowfreq": lass_lowfreq,
    # ours (final): certified, class-balanced LAGS
    "clags": clags,
    "clags_bal": lambda ctx, k, rng, **p: clags(ctx, k, rng, **dict(p, balance=True)),   # ablation
}

LABEL_AWARE = {"stratified", "el2n_easy", "el2n_hard", "lags", "lags_noswap",
               "lass", "lass_noref", "lass_lowfreq"}
