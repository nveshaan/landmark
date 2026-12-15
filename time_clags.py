"""Time C-LAGS selection on every config (dataset x feature mode x budget), one seed.

Only the selector is timed (no decoders). Nothing is written to the results store
and cached selections are NOT reused, so every timing is a fresh run.
Output: a table on stdout and a CSV (default results/clags_timing.csv).
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from lmbench.config import load_config
from lmbench.context import build_context
from lmbench.data import load_dataset
from lmbench.logging_utils import setup_logging
from lmbench.runner import _device, _rng
from lmbench.selectors import SELECTORS
from lmbench.splits import stratified_split


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/clags_only.yaml")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selector", default="clags")
    ap.add_argument("--device", help="mps | cuda | cpu | auto")
    ap.add_argument("--out", default=None, help="CSV path (default <results_dir>/clags_timing.csv)")
    a = ap.parse_args()

    cfg = load_config(a.config, {"datasets": a.datasets, "seeds": [a.seed],
                                 "selectors": [a.selector], "device": a.device})
    log = setup_logging(cfg["results_dir"], "time_clags")
    device = _device(cfg)
    if cfg.get("num_threads"):
        torch.set_num_threads(cfg["num_threads"])
    sel, params = a.selector, cfg["selector_params"].get(a.selector, {})
    out = Path(a.out or Path(cfg["results_dir"]) / f"{a.selector}_timing.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds in cfg["datasets"]:
        try:
            data = load_dataset(ds, cfg)
        except Exception as exc:  # noqa: BLE001
            log.error("could not load %s: %s", ds, exc)
            continue
        for mode in cfg["feature_modes"]:
            ctx = build_context(data, mode, cfg)
            pool, test = stratified_split(ctx.y, cfg["test_fraction"], a.seed)
            ctx.set_split(pool, test, cfg["selector_params"].get("lags", {}).get("objective_nodes", "pool"))
            for mult in cfg["budget_multipliers"]:
                budget = f"m{mult}"
                k = min(mult * ctx.num_classes, len(ctx.pool))
                ctx.diag = {}
                _sync(device)
                t0 = time.perf_counter()
                try:
                    idx = SELECTORS[sel](ctx, k, _rng(ds, mode, a.seed, sel, budget, "timing"), **params)
                    _sync(device)
                    dt = time.perf_counter() - t0
                    err = ""
                except Exception as exc:  # noqa: BLE001
                    dt, err = float("nan"), repr(exc)
                    log.error("%s/%s/%s failed: %s", ds, mode, budget, exc)
                rows.append(dict(dataset=ds, feature_mode=mode, seed=a.seed, budget=budget,
                                 n=ctx.n, num_classes=ctx.num_classes, pool=len(ctx.pool), k=k,
                                 seconds=round(dt, 4), error=err))
                log.info("%-15s %-10s %-4s n=%-7d k=%-5d %8.2fs %s", ds, mode, budget, ctx.n, k, dt, err)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["dataset"])
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if not r["error"]]
    log.info("---- total %s time over %d configs: %.1fs (CSV: %s)", sel, len(ok),
             sum(r["seconds"] for r in ok), out)
    for ds in cfg["datasets"]:
        t = [r["seconds"] for r in ok if r["dataset"] == ds]
        if t:
            log.info("  %-15s total %8.1fs  mean %7.2fs  max %7.2fs", ds, sum(t), np.mean(t), max(t))


if __name__ == "__main__":
    main()
