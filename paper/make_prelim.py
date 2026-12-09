"""Build paper/prelim_results.tex from a results directory (sanity-check tables).

usage: python make_prelim.py <results_dir> [optimality_check_output.txt]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results_small")
opt_txt = Path(sys.argv[2]) if len(sys.argv) > 2 else None
rows = [json.loads(l) for l in open(res / "results.jsonl") if l.strip().endswith("}")]
df = pd.DataFrame(rows)
order = ["random", "degree", "pagerank", "kcenter", "featprop", "leverage", "vopt",
         "stratified", "el2n_easy", "lags", "lass_noref", "lass_lowfreq", "lass", "full_pool"]
order = [s for s in order if s in set(df.selector)]
names = {"random": "Random", "degree": "Degree", "pagerank": "PageRank", "kcenter": "$k$-Center",
         "featprop": "FeatProp", "leverage": "Leverage", "vopt": "V-opt", "stratified": "Stratified",
         "el2n_easy": "EL2N-easy", "lags": "LAGS (earlier)", "lass_noref": "LASS-noref (abl.)",
         "lass_lowfreq": "LASS-lowfreq (abl.)", "lass": "\\textbf{LASS (ours)}",
         "full_pool": "\\emph{Full pool}"}
pretty = {"cora": "Cora", "citeseer": "CiteSeer", "minesweeper": "Minesweeper",
          "roman-empire": "Roman-emp.", "pubmed": "PubMed"}
datasets = [d for d in ["cora", "citeseer", "pubmed", "minesweeper", "roman-empire"]
            if d in set(df.dataset)] + [d for d in df.dataset.unique()
                                        if d not in pretty]
budgets = sorted(b for b in df.budget.unique() if b != "full")
cols = [(d, b) for d in datasets for b in budgets]
out = []
for dec in ["mlp", "gprgnn", "gcn"]:
    g = df[df.decoder == dec]
    if g.empty:
        continue
    stats = g.groupby(["selector", "dataset", "budget"]).primary.agg(["mean", "std"])
    competitors = [s for s in order if s not in ("full_pool",)]
    best = {}
    for c in cols:
        vals = [stats.loc[(s, *c), "mean"] for s in competitors if (s, *c) in stats.index]
        best[c] = max(vals) if vals else None
    hdr = " & ".join(f"{pretty.get(d, d)} {b[1:]}$C$" for d, b in cols)
    out.append("\\begin{table}[h]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}")
    out.append("\\begin{tabular}{l" + "c" * len(cols) + "}\\toprule")
    out.append(f"Selector & {hdr} \\\\ \\midrule")
    for s in order:
        cells = []
        for c in cols:
            key = (s, c[0], "full" if s == "full_pool" else c[1])
            if key not in stats.index:
                cells.append("--")
                continue
            m = stats.loc[key, "mean"]
            txt = f"{100 * m:.1f}"
            if s != "full_pool" and best[c] is not None and abs(m - best[c]) < 1e-12:
                txt = f"\\textbf{{{txt}}}"
            cells.append(txt)
        if s in ("lags", "full_pool"):
            out.append("\\midrule")
        out.append(f"{names[s]} & " + " & ".join(cells) + " \\\\")
    n_seeds = int(g.seed.nunique())
    out.append("\\bottomrule\\end{tabular}")
    out.append(f"\\caption{{Quick test, decoder \\textsc{{{dec}}}: mean over {n_seeds} seeds of the primary "
               f"metric (\\%; accuracy, ROC-AUC for Minesweeper). $k=mC$. Best non-ceiling entry in bold.}}"
               f"\\label{{tab:prelim-{dec}}}\\end{{table}}")

# certificate diagnostics (Theorem 1) for LASS
if "lass_bound" in df.columns:
    d = df[(df.selector == "lass") & df.lass_bound.notna()].drop_duplicates(
        ["dataset", "seed", "budget"])
    pool = (d.n - (0.3 * d.n).round()).astype(float)
    d = d.assign(nu_norm=d.lass_nu_final * np.sqrt(d.k / pool),
                 nu_seed_norm=d.lass_nu_seed * np.sqrt(d.k / pool))
    agg = d.groupby(["dataset", "budget"]).agg(
        r=("lass_r", "mean"), eig=("lass_n_eig", "mean"), feat=("lass_n_feat", "mean"),
        energy=("lass_energy", "mean"), nus=("nu_seed_norm", "mean"), nuf=("nu_norm", "mean"),
        bound=("lass_bound", "mean"), err=("lass_err", "mean"),
        mis=("lass_misclass_pool", "mean")).reset_index()
    out.append("\\begin{table}[h]\\centering\\footnotesize")
    out.append("\\begin{tabular}{llrrrrrrrr}\\toprule")
    out.append("Dataset & $k$ & $r$ & eig/feat & energy & $\\tilde\\nu(S_0)$ & $\\tilde\\nu(S)$ & "
               "bound & realised err. & ref.\\ dec.\\ error \\\\ \\midrule")
    for _, rr in agg.iterrows():
        out.append(f"{pretty.get(rr.dataset, rr.dataset)} & {rr.budget[1:]}$C$ & {rr.r:.0f} & "
                   f"{rr.eig:.0f}/{rr.feat:.0f} & {rr.energy:.2f} & {rr.nus:.1f} & {rr.nuf:.1f} & "
                   f"{rr.bound:.0f} & {rr.err:.0f} & {100 * rr.mis:.0f}\\% \\\\")
    out.append("\\bottomrule\\end{tabular}")
    out.append("\\caption{LASS diagnostics (pool, mean over seeds). $r$: basis size (graph eigenvectors / "
               "filtered features); energy: captured fraction of $\\|\\Y_P\\|^2$; $\\tilde\\nu$: normalised "
               "conditioning (1 is ideal); bound: right-hand side of \\cref{thm:bound}; realised err.: "
               "$\\|\\Y_P-\\hat\\Y_P\\|_F$ of the reference spectral decoder; last column: its "
               "misclassification rate on the pool.}\\label{tab:diag}\\end{table}")

if opt_txt and opt_txt.exists():
    lines = [l for l in opt_txt.read_text().splitlines() if l.startswith(("greedy", "greedy+swap"))]
    if lines:
        out.append("\\paragraph{Refinement engine vs.\\ exact optimum.} On small CSBM graphs "
                   "($n{=}40$, pool 22, $k{=}4$, 20 instances), exhaustive search over all "
                   "$\\binom{22}{4}$ sets of the ridge surrogate of \\cref{sec:refine} gives:")
        out.append("\\begin{center}\\small\\begin{tabular}{lccc}\\toprule Variant & mean ratio & min ratio & "
                   "exact optimum found \\\\ \\midrule")
        for l in lines:
            name = l.split()[0]
            mean = l.split("mean ")[1].split()[0]
            mn = l.split("min ")[1].split()[0]
            pct = l.split("optimum in ")[1].split("%")[0]
            out.append(f"{name} & {mean} & {mn} & {pct}\\% \\\\")
        out.append("\\bottomrule\\end{tabular}\\end{center}")
Path(__file__).with_name("prelim_results.tex").write_text("\n".join(out) + "\n")
print("wrote prelim_results.tex")
