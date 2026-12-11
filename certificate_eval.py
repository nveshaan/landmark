"""Is the certificate a useful, cheap predictor of GNN quality?

For every cached landmark set (results/selections/*.npy) of every selector,
this script computes the C-LAGS certificate with ONE shared label-aligned basis
per (dataset, feature mode, seed, budget), so all selectors are scored on equal
terms:
    nu          ||U_S^+||                         (conditioning)
    bound       (1 + nu) ||E_P||                  (Theorem: worst-case form)
    bound_tight ||E_P|| + nu ||E_S||              (tighter form)
    ref_acc     pool accuracy of the reference spectral decoder U U_S^+ Y_S
It then joins these with the GNN results in results.jsonl and measures the
Spearman / Kendall rank correlation across selectors between the certificate
and the decoder's test metric, both
  (a) per run group (dataset, mode, seed, budget, decoder), averaged, and
  (b) on selector means (AUBC-style, averaged over seeds and budgets).
Two naive predictors are reported for reference: number of classes covered, and
a random score.

Resumable: certificates are appended to results/certificates.jsonl and skipped
on re-run. Outputs go to results/summary/certificate_*.csv / .md.

usage:
  python certificate_eval.py --config configs/default.yaml
  python certificate_eval.py --config configs/default.yaml --datasets cora tolokers --seeds 0 1 2
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from lmbench.config import load_config
from lmbench.context import build_context
from lmbench.data import load_dataset
from lmbench.logging_utils import get_logger, setup_logging
from lmbench.selectors.clags import certificate_basis
from lmbench.selectors.spectral import pinv_norm
from lmbench.splits import stratified_split


def _rng(*parts):
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def certificate(U, captured, Yp, P, S, y):
    """All certificate quantities for landmark set S (indices into V)."""
    pos = np.searchsorted(P, S)
    if len(pos) == 0 or np.any(pos >= len(P)) or np.any(P[np.minimum(pos, len(P) - 1)] != S):
        return None                                  # S not inside this pool
    US = U[S]
    nu = pinv_norm(US)
    E_norm = float(np.sqrt(max((Yp ** 2).sum() * (1 - captured), 0.0)))
    UP = U[P]
    E = Yp - UP @ (UP.T @ Yp)
    E_S = float(np.linalg.norm(E[pos]))
    Yhat = UP @ np.linalg.lstsq(US, Yp[pos], rcond=None)[0]
    finite = np.isfinite(nu)
    return dict(nu=nu if finite else 1e12, nu_norm=(nu * np.sqrt(len(S) / len(P))) if finite else 1e12,
                bound=(1 + nu) * E_norm if finite else 1e12,
                bound_tight=(E_norm + nu * E_S) if finite else 1e12,
                ref_err=float(np.linalg.norm(Yp - Yhat)),
                ref_acc=float(np.mean(Yhat.argmax(1) == y[P])),
                rank_ok=bool(finite), r=int(U.shape[1]), energy=float(captured))


def compute(cfg, args):
    log = get_logger()
    res = Path(cfg["results_dir"])
    sel_dir = res / "selections"
    out_path = res / "certificates.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                r = json.loads(line)
                done.add((r["dataset"], r["feature_mode"], r["seed"], r["selector"], r["budget"]))
            except (json.JSONDecodeError, KeyError):
                pass
    files = sorted(sel_dir.glob("*.npy"))
    jobs = {}
    for f in files:
        parts = f.stem.split("__")
        if len(parts) != 5 or not (parts[4].startswith("m") and parts[4][1:].isdigit()):
            continue
        ds, mode, s, sel, budget = parts
        seed = int(s[1:])
        if args.datasets and ds not in args.datasets:
            continue
        if args.seeds is not None and seed not in args.seeds:
            continue
        if (ds, mode, seed, sel, budget) in done:
            continue
        jobs.setdefault((ds, mode, seed), []).append((sel, budget, f))
    log.info("%d landmark sets to certify (%d already done)", sum(map(len, jobs.values())), len(done))
    p = cfg["selector_params"].get("clags", {})
    with open(out_path, "a") as fh:
        for (ds, mode, seed), items in sorted(jobs.items()):
            data = load_dataset(ds, cfg)
            ctx = build_context(data, mode, cfg)
            pool, test = stratified_split(ctx.y, cfg["test_fraction"], seed)
            ctx.set_split(pool, test, "pool")
            by_budget = {}
            for sel, budget, f in items:
                by_budget.setdefault(budget, []).append((sel, f))
            for budget, lst in sorted(by_budget.items()):
                k = int(budget[1:]) * ctx.num_classes
                U, captured, Yp = certificate_basis(ctx, k, _rng(ds, mode, seed, "cert"),
                                                    p.get("r0", 64), p.get("hops", 2), p.get("rho", 0.9),
                                                    p.get("beta", 2.0), p.get("r_cap", 256))
                for sel, f in lst:
                    try:
                        S = np.sort(np.load(f))
                    except Exception:  # noqa: BLE001  (empty / corrupt file)
                        continue
                    c = certificate(U, captured, Yp, ctx.pool, S, ctx.y)
                    if c is None:
                        continue
                    row = dict(dataset=ds, feature_mode=mode, seed=seed, selector=sel, budget=budget,
                               k=int(len(S)), **{a: (round(b, 6) if isinstance(b, float) else b)
                                                  for a, b in c.items()})
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            log.info("certified %s / %s / seed %d (%d sets)", ds, mode, seed, len(items))


def analyse(cfg):
    log = get_logger()
    res = Path(cfg["results_dir"])
    cert = pd.DataFrame([json.loads(l) for l in open(res / "certificates.jsonl") if l.strip().endswith("}")])
    runs = pd.DataFrame([json.loads(l) for l in open(res / "results.jsonl") if l.strip().endswith("}")])
    runs = runs[runs.budget != "full"]
    keys = ["dataset", "feature_mode", "seed", "selector", "budget"]
    cert = cert.drop_duplicates(keys, keep="last")
    df = runs.merge(cert, on=keys, suffixes=("", "_cert"))
    rng = np.random.default_rng(0)
    df["random_score"] = rng.random(len(df))
    # predictors: higher score = predicted better
    preds = {"-bound_tight": -np.log1p(df.bound_tight), "-bound": -np.log1p(df.bound),
             "-nu_norm": -np.log(df.nu_norm), "ref_acc": df.ref_acc,
             "classes_covered": df.classes_covered, "random": df.random_score}
    for name, v in preds.items():
        df["pred:" + name] = v

    # (a) per group, averaged
    rows = []
    group = ["dataset", "feature_mode", "seed", "budget", "decoder"]
    for key, g in df.groupby(group):
        if g.selector.nunique() < 5:
            continue
        for name in preds:
            x, y = g["pred:" + name], g.primary
            if x.nunique() < 2 or y.nunique() < 2:
                continue
            rows.append(dict(zip(group, key), predictor=name,
                             spearman=spearmanr(x, y).statistic, kendall=kendalltau(x, y).statistic,
                             n_selectors=len(g)))
    per = pd.DataFrame(rows)
    out = res / "summary"
    out.mkdir(exist_ok=True)
    per.to_csv(out / "certificate_corr_per_group.csv", index=False)
    a = per.groupby(["feature_mode", "decoder", "predictor"])[["spearman", "kendall"]].mean().round(3)
    a.to_csv(out / "certificate_corr_summary.csv")
    d = per.groupby(["dataset", "feature_mode", "decoder", "predictor"]).spearman.mean().unstack("predictor").round(3)
    d.to_csv(out / "certificate_corr_by_dataset.csv")

    # (b) on selector means (over seeds and budgets)
    rows = []
    for key, g in df.groupby(["dataset", "feature_mode", "decoder"]):
        m = g.groupby("selector")[["primary"] + ["pred:" + n for n in preds]].mean()
        if len(m) < 5:
            continue
        for name in preds:
            rows.append(dict(dataset=key[0], feature_mode=key[1], decoder=key[2], predictor=name,
                             spearman=spearmanr(m["pred:" + name], m.primary).statistic))
    means = pd.DataFrame(rows)
    means.to_csv(out / "certificate_corr_selector_means.csv", index=False)
    b = means.groupby(["feature_mode", "decoder", "predictor"]).spearman.mean().round(3)

    md = ["# Certificate as a predictor of decoder quality", "",
          "Spearman rank correlation across selectors (higher = the certificate ranks selectors like the GNN does).",
          "", "## (a) Per run group (dataset, mode, seed, budget, decoder), averaged", "",
          a.reset_index().pivot_table(index="predictor", columns=["feature_mode", "decoder"],
                                      values="spearman").to_markdown(), "",
          "## (b) On selector means (over seeds and budgets), averaged over datasets", "",
          b.reset_index().pivot_table(index="predictor", columns=["feature_mode", "decoder"],
                                      values="spearman").to_markdown(), "",
          "## Per dataset, GPR-GNN, original features (per-group Spearman, averaged)", ""]
    try:
        md.append(d.xs(("original", "gprgnn"), level=("feature_mode", "decoder")).to_markdown())
    except KeyError:
        pass
    (out / "certificate_corr.md").write_text("\n".join(md) + "\n")
    log.info("\n%s", "\n".join(md[:14]))
    log.info("written to %s", out / "certificate_corr.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--results-dir")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, {"results_dir": args.results_dir})
    setup_logging(cfg["results_dir"], "certificates")
    try:
        if not args.analyse_only:
            compute(cfg, args)
    except KeyboardInterrupt:
        get_logger().warning("interrupted; re-run to resume")
    analyse(cfg)


if __name__ == "__main__":
    main()
