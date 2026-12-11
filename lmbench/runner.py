"""Benchmark loop: dataset -> feature mode -> seed -> selector -> budget -> decoder.

Resumable: finished runs (results.jsonl) are skipped and cached selections are
reused, so re-running the same command continues where it stopped.
"""
from __future__ import annotations

import hashlib
import time
import traceback
from datetime import datetime

import numpy as np
import torch

from . import __version__
from .context import build_context
from .data import load_dataset
from .decoders import DecoderRunner
from .logging_utils import Progress, get_logger
from .metrics import evaluate, guarantee_fields
from .selectors import SELECTORS
from .splits import stratified_split
from .store import ResultStore

FULL = "full"   # budget label of the full-pool ceiling run


def _rng(*parts) -> np.random.Generator:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def _device(cfg) -> torch.device:
    if cfg["device"] == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(cfg["device"])


def _budget_labels(cfg) -> list:
    labels = [f"m{m}" for m in cfg["budget_multipliers"]]
    return labels


def plan_jobs(cfg) -> list[dict]:
    """Every (dataset, mode, seed, selector, budget, decoder) combination."""
    jobs = []
    for ds in cfg["datasets"]:
        for mode in cfg["feature_modes"]:
            for seed in cfg["seeds"]:
                for dec in cfg["decoders"]:
                    if cfg["include_full_pool_ceiling"]:
                        jobs.append(dict(dataset=ds, feature_mode=mode, seed=seed,
                                         selector="full_pool", budget=FULL, decoder=dec))
                    for sel in cfg["selectors"]:
                        for b in _budget_labels(cfg):
                            jobs.append(dict(dataset=ds, feature_mode=mode, seed=seed,
                                             selector=sel, budget=b, decoder=dec))
    return jobs


def run(cfg: dict):
    log = get_logger()
    if cfg.get("num_threads"):
        torch.set_num_threads(cfg["num_threads"])
    device = _device(cfg)
    store = ResultStore(cfg["results_dir"])
    jobs = plan_jobs(cfg)
    n_done = sum(store.is_done(**j) for j in jobs)
    log.info("lmbench %s | device=%s | %d jobs planned, %d already done, %d to run",
             __version__, device, len(jobs), n_done, len(jobs) - n_done)
    prog = Progress(len(jobs), n_done)
    unknown = [s for s in cfg["selectors"] if s not in SELECTORS]
    if unknown:
        raise KeyError(f"unknown selectors {unknown}; available: {sorted(SELECTORS)}")

    for ds in cfg["datasets"]:
        ds_jobs = [j for j in jobs if j["dataset"] == ds]
        if all(store.is_done(**j) for j in ds_jobs):
            log.info("== %s: all done, skipping", ds)
            continue
        try:
            data = load_dataset(ds, cfg)
        except Exception as exc:  # noqa: BLE001
            log.error("could not load %s: %s", ds, exc)
            store.add_error(dict(dataset=ds, stage="load", error=repr(exc)))
            if not cfg["continue_on_error"]:
                raise
            continue
        for mode in cfg["feature_modes"]:
            m_jobs = [j for j in ds_jobs if j["feature_mode"] == mode]
            if all(store.is_done(**j) for j in m_jobs):
                continue
            ctx = build_context(data, mode, cfg)
            log.info("== %s / %s | n=%d C=%d edge-homophily=%.3f adjusted=%.3f",
                     ds, mode, ctx.n, ctx.num_classes, ctx.homophily, ctx.adj_homophily)
            dec_runner = DecoderRunner(ctx, device)
            for seed in cfg["seeds"]:
                s_jobs = [j for j in m_jobs if j["seed"] == seed]
                if all(store.is_done(**j) for j in s_jobs):
                    continue
                pool, test = stratified_split(ctx.y, cfg["test_fraction"], seed)
                obj = cfg["selector_params"].get("lags", {}).get("objective_nodes", "pool")
                ctx.set_split(pool, test, obj)
                _run_seed(cfg, ctx, dec_runner, store, prog, seed, s_jobs)
    log.info("finished. results in %s", store.path)


def _run_seed(cfg, ctx, dec_runner, store, prog, seed, s_jobs):
    log = get_logger()
    groups = {}
    for j in s_jobs:
        groups.setdefault((j["selector"], j["budget"]), []).append(j)
    for (sel, budget), g_jobs in groups.items():
        todo = [j for j in g_jobs if not store.is_done(**j)]
        if not todo:
            continue
        key = (ctx.name, ctx.mode, seed, sel, budget)
        t0 = time.time()
        try:
            idx = store.load_selection(*key)
            sel_time = 0.0
            if idx is None:
                ctx.diag = {}
                if sel == "full_pool":
                    idx = ctx.pool
                else:
                    k = int(budget[1:]) * ctx.num_classes
                    k = min(k, len(ctx.pool))
                    params = cfg["selector_params"].get(sel.split("_")[0] if sel.startswith("lass") else sel, {})
                    idx = np.asarray(SELECTORS[sel](ctx, k, _rng(*key), **params), dtype=np.int64)
                    _check_selection(idx, k, ctx.pool, sel)
                sel_time = time.time() - t0
                store.save_selection(idx, *key)
                store.save_diag(getattr(ctx, "diag", {}) or {}, *key)
            diag = store.load_diag(*key)
        except Exception as exc:  # noqa: BLE001
            log.error("selector %s failed on %s: %s", sel, key, exc)
            store.add_error(dict(zip(("dataset", "feature_mode", "seed", "selector", "budget"), key),
                                 stage="select", error=repr(exc), tb=traceback.format_exc()))
            if not cfg["continue_on_error"]:
                raise
            continue

        for j in todo:
            t1 = time.time()
            try:
                probs = dec_runner.predict(j["decoder"], idx, cfg["decoder_params"], seed)
                met = evaluate(probs, ctx.y, ctx.test, ctx.is_binary)
                if sel != "full_pool":   # test-set guarantee (Theorem: transductive bound)
                    met.update(guarantee_fields(probs, ctx.y, ctx.pool, ctx.test, len(idx),
                                                cfg.get("guarantee_delta", 0.05)))
            except Exception as exc:  # noqa: BLE001
                log.error("decoder %s failed on %s: %s", j["decoder"], key, exc)
                store.add_error(dict(j, stage="decode", error=repr(exc), tb=traceback.format_exc()))
                if not cfg["continue_on_error"]:
                    raise
                continue
            row = dict(j, k=int(len(idx)), num_classes=ctx.num_classes, n=ctx.n,
                       homophily=ctx.homophily, adj_homophily=ctx.adj_homophily,
                       select_time=round(sel_time, 4), train_time=round(time.time() - t1, 4),
                       classes_covered=int(len(np.unique(ctx.y[idx]))),
                       timestamp=datetime.now().isoformat(timespec="seconds"),
                       version=__version__, **met, **diag)
            store.add(row)
            log.info("%s %-11s %-6s %-6s %s=%.4f (k=%d, sel %.1fs, dec %.1fs)",
                     prog.tick(), sel, budget, j["decoder"], met["primary_name"],
                     met["primary"], len(idx), sel_time, row["train_time"])


def _check_selection(idx, k, pool, name):
    if len(idx) != k or len(np.unique(idx)) != k:
        raise ValueError(f"{name}: expected {k} distinct nodes, got {len(np.unique(idx))}")
    if not np.isin(idx, pool).all():
        raise ValueError(f"{name}: selected nodes outside the pool")
