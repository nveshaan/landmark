"""Step 1: download and pre-process every dataset in the config (and cache the
selector/decoder features), printing basic statistics. Safe to re-run."""
import argparse

from lmbench.config import load_config
from lmbench.context import build_context
from lmbench.data import load_dataset
from lmbench.logging_utils import setup_logging


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--no-features", action="store_true", help="only download")
    a = ap.parse_args()
    cfg = load_config(a.config, {"datasets": a.datasets})
    log = setup_logging(cfg["results_dir"], "prepare")
    rows = []
    for name in cfg["datasets"]:
        try:
            d = load_dataset(name, cfg)
        except Exception as exc:  # noqa: BLE001
            log.error("%s: FAILED (%s)", name, exc)
            continue
        ctx = None
        if not a.no_features:
            for mode in cfg["feature_modes"]:
                ctx = build_context(d, mode, cfg)
        h = f"{ctx.homophily:.3f} / {ctx.adj_homophily:.3f}" if ctx else "-"
        rows.append((name, d.num_nodes, d.A.nnz // 2, d.X.shape[1], d.num_classes, h))
        log.info("%s ready", name)
    log.info("%-18s %9s %10s %7s %4s  %s", "dataset", "nodes", "edges", "feat", "C",
             "homophily (edge / adjusted)")
    for r in rows:
        log.info("%-18s %9d %10d %7d %4d  %s", *r)


if __name__ == "__main__":
    main()
