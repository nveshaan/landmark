"""Build testcheck.tex from <results>/summary/test_guarantee.csv."""
import sys
from pathlib import Path
import pandas as pd

g = pd.read_csv(Path(sys.argv[1]) / "summary" / "test_guarantee.csv")
pretty = {"cora": "Cora", "pubmed": "PubMed"}
L = ["\\begin{table}[h]\\centering\\small",
     "\\begin{tabular}{llcrcccccc}\\toprule",
     "Dataset & Decoder & $k$ & runs & err$_P$ & err$_T$ & max gap & $\\Delta_k$ & bound & coverage \\\\ \\midrule"]
for _, r in g.sort_values(["dataset", "decoder", "k"]).iterrows():
    L.append(f"{pretty.get(r.dataset, r.dataset)} & {r.decoder.upper().replace('GPRGNN','GPR-GNN')} & {int(r.k)} & {int(r.runs)} & "
             f"{r.err_pool:.3f} & {r.err_test:.3f} & {r.max_gap:+.3f} & {r.slack:.3f} & {r.bound:.3f} & {100*r.coverage:.0f}\\% \\\\")
n = int(g.runs.sum())
L += ["\\bottomrule\\end{tabular}",
      f"\\caption{{Empirical check of \\cref{{thm:test}} ($\\delta=0.05$): {n} runs (Random, FeatProp, LAGS and C-LAGS; 3 seeds; "
      "30\\% stratified test split). err$_P$ and err$_T$ are the decoder's mean error on the pool and test nodes; "
      "max gap is the largest observed err$_T-$err$_P$; bound $=$ err$_P+\\Delta_k$; coverage is the fraction of runs "
      "with err$_T\\le$ bound (theory: $\\ge95\\%$).}\\label{tab:testcheck}\\end{table}"]
(Path(__file__).with_name("testcheck.tex")).write_text("\n".join(L) + "\n")
print("wrote testcheck.tex")
