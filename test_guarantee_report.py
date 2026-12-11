"""Report the test-set guarantee for every run that logged it.

For each (dataset, feature mode, decoder, budget), summarises over seeds and
selectors:
  err_pool        decoder's error on the pool (computable without test labels)
  err_test        decoder's error on the test set
  bound           err_pool + Δ  (uniform-split theorem)
  bound_strat     stratified form (our splits are stratified by class)
  coverage        fraction of runs with err_test ≤ bound   (theory: ≥ 1−δ)
  ber_*           the same for the balanced error rate
Outputs results/summary/test_guarantee.csv and .md.

usage: python test_guarantee_report.py --results-dir results
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()
    res = Path(a.results_dir)
    rows = [json.loads(l) for l in open(res / "results.jsonl") if l.strip().endswith("}")]
    df = pd.DataFrame(rows)
    if "err_test_bound" not in df:
        print("no run has logged the guarantee yet (needs runs made with v0.5 or later)")
        return
    df = df[df.err_test_bound.notna()].copy()
    df["slack"] = df.err_test_bound - df.err_pool
    df["cov"] = df.err_test <= df.err_test_bound
    df["cov_strat"] = df.err_test <= df.err_test_bound_strat
    df["cov_ber"] = df.ber_test <= df.ber_test_bound
    df["gap"] = df.err_test - df.err_pool
    g = df.groupby(["dataset", "feature_mode", "decoder", "budget"]).agg(
        runs=("seed", "size"), k=("k", "first"), err_pool=("err_pool", "mean"), err_test=("err_test", "mean"),
        gap=("gap", "mean"), max_gap=("gap", "max"), slack=("slack", "mean"),
        bound=("err_test_bound", "mean"), bound_strat=("err_test_bound_strat", "mean"),
        coverage=("cov", "mean"), coverage_strat=("cov_strat", "mean"),
        ber_test=("ber_test", "mean"), ber_bound=("ber_test_bound", "mean"), coverage_ber=("cov_ber", "mean"),
    ).round(3).reset_index()
    out = res / "summary"
    out.mkdir(exist_ok=True)
    g.to_csv(out / "test_guarantee.csv", index=False)
    lines = ["# Test-set guarantee (err_test ≤ err_pool + Δ, δ = 0.05)", "",
             f"Runs with the guarantee logged: {len(df)}. Overall coverage: uniform {df['cov'].mean():.3f}, "
             f"stratified {df.cov_strat.mean():.3f}, balanced {df.cov_ber.mean():.3f} "
             f"(theory: ≥ 0.95). Largest observed test-minus-pool gap: {df.gap.max():.3f}.", "",
             g.to_markdown(index=False)]
    (out / "test_guarantee.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:3]))
    print(f"written to {out / 'test_guarantee.md'}")


if __name__ == "__main__":
    main()
