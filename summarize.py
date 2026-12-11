"""Step 3: aggregate results.jsonl into tables, statistics and a figure.

Outputs (results/summary/):
  main_<mode>_<decoder>_<budget>.md/.csv   mean ± std of the primary metric
  aubc.csv                                 area under the budget curve
  normalized_gain.csv                      (Q - Q_random) / (Q_full - Q_random)
  ranks.csv                                average rank (by AUBC) across datasets
  wilcoxon.csv                             paired test, ours vs each baseline
  friedman.csv                             Friedman test across datasets
  gain_vs_homophily.png                    ours minus best baseline vs homophily
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

OURS = "clags"


def load(results_dir):
    rows = []
    with open(Path(results_dir) / "results.jsonl") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return pd.DataFrame(rows)


def fmt(mean, std):
    return f"{100 * mean:.1f} ± {100 * std:.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--ours", default=OURS)
    a = ap.parse_args()
    df = load(a.results_dir)
    out = Path(a.results_dir) / "summary"
    out.mkdir(exist_ok=True)
    budgets = df[df.budget != "full"]
    full = df[df.budget == "full"]

    # 1. main tables: one per (mode, decoder, budget)
    for (mode, dec, b), g in budgets.groupby(["feature_mode", "decoder", "budget"]):
        agg = g.groupby(["dataset", "selector"]).primary.agg(["mean", "std"]).reset_index()
        tab = agg.pivot(index="dataset", columns="selector", values="mean")
        cell = agg.assign(cell=[fmt(m, s if s == s else 0) for m, s in zip(agg["mean"], agg["std"])]) \
                  .pivot(index="dataset", columns="selector", values="cell")
        best = tab.idxmax(axis=1)
        for ds_name, col in best.items():
            cell.loc[ds_name, col] = f"**{cell.loc[ds_name, col]}**"
        cell.to_csv(out / f"main_{mode}_{dec}_{b}.csv")
        (out / f"main_{mode}_{dec}_{b}.md").write_text(cell.to_markdown())

    # 2. AUBC per seed = mean over budgets
    aubc = budgets.groupby(["dataset", "feature_mode", "decoder", "selector", "seed"]) \
                  .primary.mean().rename("aubc").reset_index()
    aubc_s = aubc.groupby(["dataset", "feature_mode", "decoder", "selector"]).aubc \
                 .agg(["mean", "std"]).reset_index()
    aubc_s.to_csv(out / "aubc.csv", index=False)

    # 3. normalised gain (needs random + full-pool ceiling)
    if not full.empty and "random" in budgets.selector.unique():
        ceil = full.groupby(["dataset", "feature_mode", "decoder", "seed"]).primary.mean().rename("q_full")
        rnd = budgets[budgets.selector == "random"].groupby(
            ["dataset", "feature_mode", "decoder", "seed", "budget"]).primary.mean().rename("q_rand")
        ng = budgets.join(ceil, on=["dataset", "feature_mode", "decoder", "seed"]) \
                    .join(rnd, on=["dataset", "feature_mode", "decoder", "seed", "budget"])
        ng["norm_gain"] = (ng.primary - ng.q_rand) / (ng.q_full - ng.q_rand).replace(0, np.nan)
        ng.groupby(["dataset", "feature_mode", "decoder", "selector", "budget"]).norm_gain \
          .agg(["mean", "std"]).reset_index().to_csv(out / "normalized_gain.csv", index=False)

    # 4. average rank by AUBC across datasets
    ranks = aubc_s.copy()
    ranks["rank"] = ranks.groupby(["dataset", "feature_mode", "decoder"])["mean"] \
                         .rank(ascending=False)
    ranks.groupby(["feature_mode", "decoder", "selector"])["rank"].mean() \
         .reset_index().sort_values(["feature_mode", "decoder", "rank"]) \
         .to_csv(out / "ranks.csv", index=False)

    # 5. paired Wilcoxon over seeds: ours vs each baseline, per dataset/budget
    rows = []
    for key, g in budgets.groupby(["dataset", "feature_mode", "decoder", "budget"]):
        piv = g.pivot_table(index="seed", columns="selector", values="primary")
        if a.ours not in piv:
            continue
        for b in piv.columns.drop(a.ours):
            pair = piv[[a.ours, b]].dropna()
            diff = pair[a.ours] - pair[b]
            p = wilcoxon(diff).pvalue if len(pair) >= 5 and np.any(diff != 0) else np.nan
            rows.append(dict(zip(["dataset", "feature_mode", "decoder", "budget"], key),
                             baseline=b, mean_diff=diff.mean(), p_value=p, n_seeds=len(pair)))
    pd.DataFrame(rows).to_csv(out / "wilcoxon.csv", index=False)

    # 6. Friedman test across datasets (AUBC)
    rows = []
    for key, g in aubc_s.groupby(["feature_mode", "decoder"]):
        piv = g.pivot(index="dataset", columns="selector", values="mean").dropna()
        if piv.shape[0] >= 3 and piv.shape[1] >= 3:
            st = friedmanchisquare(*[piv[c] for c in piv.columns])
            rows.append(dict(feature_mode=key[0], decoder=key[1], stat=st.statistic,
                             p_value=st.pvalue, n_datasets=piv.shape[0]))
    pd.DataFrame(rows).to_csv(out / "friedman.csv", index=False)

    # 7. gain of ours over the best baseline vs homophily
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        hom = df.groupby("dataset").adj_homophily.first()
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for (mode, dec), g in aubc_s.groupby(["feature_mode", "decoder"]):
            piv = g.pivot(index="dataset", columns="selector", values="mean")
            if a.ours not in piv:
                continue
            gain = piv[a.ours] - piv.drop(columns=a.ours).max(axis=1)
            ax.scatter(hom[gain.index], 100 * gain, label=f"{mode}/{dec}")
            for ds_name, gv in gain.items():
                ax.annotate(ds_name, (hom[ds_name], 100 * gv), fontsize=6)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel("adjusted homophily")
        ax.set_ylabel(f"{a.ours} − best baseline (AUBC, pts)")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / "gain_vs_homophily.png", dpi=200)
    except Exception as exc:  # noqa: BLE001
        print("figure skipped:", exc)
    print(f"summary written to {out}")


if __name__ == "__main__":
    main()
