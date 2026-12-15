"""Sweep the PCA dimension of the selector representation Z for C-LAGS.

For every dim in --dims, Z = PCA_dim([X, ÂX, ..., (I-Â)^h X]) is recomputed
(multi_hop_representation) and C-LAGS is run on every dataset x feature mode x
budget x seed, evaluated with every decoder. Only Z changes between dims: the
base features (X_base, reduced to features.svd_dim) and decoder inputs are the
same as in the main benchmark, so differences isolate the selector's PCA dim.

Base features are loaded from the main benchmark's cache (<cache-from>/cache),
so they are not recomputed. Each dim writes its own resumable store:
    <out>/dim<d>/results.jsonl, selections/, errors.jsonl
Re-run the same command to resume after an interruption.

At the end, <out>/summary.csv holds mean / std of the primary metric over seeds
per (dataset, feature_mode, budget, decoder, dim), plus the effective dim
(capped by the number of columns, e.g. minesweeper has few raw features).
"""
import argparse
import json
import signal
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch

from lmbench.config import load_config
from lmbench.context import build_context
from lmbench.data import load_dataset
from lmbench.decoders import DecoderRunner
from lmbench.graph import multi_hop_representation
from lmbench.logging_utils import Progress, setup_logging
from lmbench.runner import _device, _run_seed, plan_jobs
from lmbench.splits import stratified_split
from lmbench.store import ResultStore

DIMS = [3, 10, 20, 30, 65, 100, 150, 200]


def run_sweep(cfg, dims, out, log):
    if cfg.get("num_threads"):
        torch.set_num_threads(cfg["num_threads"])
    device = _device(cfg)
    jobs = plan_jobs(cfg)
    stores = {d: ResultStore(out / f"dim{d}") for d in dims}
    total = len(jobs) * len(dims)
    n_done = sum(stores[d].is_done(**j) for d in dims for j in jobs)
    log.info("PCA sweep | device=%s | dims=%s | %d jobs, %d done, %d to run",
             device, dims, total, n_done, total - n_done)
    prog = Progress(total, n_done)
    manifest_path = out / "effective_dims.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    obj = cfg["selector_params"].get("lags", {}).get("objective_nodes", "pool")
    hops = cfg["features"]["hops"]

    for ds in cfg["datasets"]:
        ds_jobs = [j for j in jobs if j["dataset"] == ds]
        if all(stores[d].is_done(**j) for d in dims for j in ds_jobs):
            log.info("== %s: all done, skipping", ds)
            continue
        try:
            data = load_dataset(ds, cfg)
        except Exception as exc:  # noqa: BLE001
            log.error("could not load %s: %s", ds, exc)
            continue
        for mode in cfg["feature_modes"]:
            m_jobs = [j for j in ds_jobs if j["feature_mode"] == mode]
            if all(stores[d].is_done(**j) for d in dims for j in m_jobs):
                continue
            ctx = build_context(data, mode, cfg)      # X_base, X_dec, Ahat (cached)
            dec_runner = DecoderRunner(ctx, device)   # independent of Z
            for d in dims:
                store = stores[d]
                if all(store.is_done(**j) for j in m_jobs):
                    continue
                ctx.Z, _ = multi_hop_representation(ctx.X_base, ctx.Ahat, hops, d)
                eff = int(ctx.Z.shape[1])
                manifest[f"{ds}|{mode}|{d}"] = eff
                manifest_path.write_text(json.dumps(manifest, indent=1))
                log.info("== %s / %s | dim=%d (effective %d) | n=%d C=%d",
                         ds, mode, d, eff, ctx.n, ctx.num_classes)
                for seed in cfg["seeds"]:
                    s_jobs = [j for j in m_jobs if j["seed"] == seed]
                    if all(store.is_done(**j) for j in s_jobs):
                        continue
                    pool, test = stratified_split(ctx.y, cfg["test_fraction"], seed)
                    ctx.set_split(pool, test, obj)
                    _run_seed(cfg, ctx, dec_runner, store, prog, seed, s_jobs)


def summarize(dims, out, log):
    manifest_path = out / "effective_dims.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    frames = []
    for d in dims:
        p = out / f"dim{d}" / "results.jsonl"
        if not p.exists():
            continue
        rows = []
        with open(p) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        if rows:
            frames.append(pd.DataFrame(rows).assign(dim=d))
    if not frames:
        log.warning("no results to summarize")
        return
    df = pd.concat(frames, ignore_index=True)
    keys = ["dataset", "feature_mode", "budget", "decoder", "dim"]
    s = (df.groupby(keys)
           .agg(metric=("primary_name", "first"), mean=("primary", "mean"),
                std=("primary", "std"), n_seeds=("seed", "nunique"),
                select_time=("select_time", "mean"))
           .reset_index())
    s["effective_dim"] = [manifest.get(f"{r.dataset}|{r.feature_mode}|{r.dim}")
                          for r in s.itertuples()]
    s["budget_mult"] = s["budget"].str[1:].astype(int)
    s = s.sort_values(["dataset", "feature_mode", "decoder", "budget_mult", "dim"])
    s.drop(columns="budget_mult").to_csv(out / "summary.csv", index=False)
    log.info("summary written to %s (%d rows)", out / "summary.csv", len(s))

    # compact view: mean over budgets and decoders, one column per dim
    wide = (s.groupby(["dataset", "feature_mode", "dim"])["mean"].mean()
             .unstack("dim").mul(100).round(1))
    wide.to_csv(out / "summary_by_dim.csv")
    log.info("mean primary metric (%%) over budgets x decoders:\n%s", wide.to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/clags_only.yaml")
    ap.add_argument("--dims", nargs="*", type=int, default=DIMS)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--decoders", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/pca_sweep", help="output root")
    ap.add_argument("--cache-from", default=None,
                    help="results dir whose cache/ holds base features "
                         "(default: the config's results_dir)")
    ap.add_argument("--device", help="mps | cuda | cpu | auto")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config, {"datasets": a.datasets, "decoders": a.decoders,
                                 "seeds": a.seeds, "device": a.device})
    cfg = deepcopy(cfg)
    cfg["selectors"] = ["clags"]
    cfg["include_full_pool_ceiling"] = False
    if a.cache_from:
        cfg["results_dir"] = a.cache_from   # only used by build_context for its cache
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logging(str(out), "pca_sweep")

    if not a.summarize_only:
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            run_sweep(cfg, a.dims, out, log)
        except KeyboardInterrupt:
            log.warning("interrupted. Finished runs are saved; re-run the same command to resume.")
            summarize(a.dims, out, log)
            sys.exit(130)
    summarize(a.dims, out, log)


if __name__ == "__main__":
    main()
