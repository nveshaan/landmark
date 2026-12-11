# lmbench — Landmark selection for label recovery on graphs

All node labels are known. Choose **k landmark nodes** whose labels, given to a
fixed decoder, let it recover the labels of the remaining nodes as accurately as
possible, on both homophilous and heterophilous graphs.

Our method is **C-LAGS** (Certified, class-Balanced Label-Aware Greedy Selection), in `lmbench/selectors/clags.py`:
1. Class-balanced or unweighted ridge surrogate, matched to the evaluation metric (`balance="auto"`:
   balanced when the metric is ROC-AUC on binary data, unweighted for accuracy).
2. One landmark per class, then greedy selection with exact rank-one updates, then 1-swap search.
3. An a-posteriori **certificate** for the chosen set: (1+ν)·||E_P|| and the tighter ||E_P|| + ν·||E_S||,
   logged as `cert_*` columns. An optional guard `tau` caps how far swaps can loosen it.

Variants and ablations: `clags_bal` (always balanced), `lags` (never balanced), `lass` (a-priori
guarantee via frozen Q-DEIM seeds), `lass_noref`, `lass_lowfreq`.
See `paper/main.pdf` for the method, theorems with proofs, and results.

## Re-running only C-LAGS on an existing results folder

```bat
:: keep the old (always-balanced) C-LAGS runs as the ablation 'clags_bal' ...
python remove_selector.py --results-dir results --selectors clags --rename-to clags_bal
:: ... or delete them instead:
::   python remove_selector.py --results-dir results --selectors clags
python run_benchmark.py --config configs\clags_only.yaml --dry-run
python run_benchmark.py --config configs\clags_only.yaml
python summarize.py --results-dir results --ours clags
```

## Is the certificate a useful quality predictor?

```bat
python certificate_eval.py --config configs\default.yaml
```
This computes the certificate for every cached landmark set of every selector, using one shared
basis per (dataset, mode, seed, budget). It then reports the Spearman / Kendall rank correlation
across selectors between the certificate and GNN accuracy, with class coverage and a random score
as reference predictors. Results go to `results/summary/certificate_corr.md` plus CSVs. It is
resumable and supports `--datasets` / `--seeds` to restrict the run.

## Test-set guarantee

Every run (from v0.5 on) also logs the decoder's pool error, its test error, and the
bound "test error ≤ pool error + Δ_k" (Theorem 4 in the paper; δ = 0.05). It holds for any
decoder that sees only the landmark labels, uniformly over all landmark sets. Summary:
```bat
python test_guarantee_report.py --results-dir results
```

## Quick start

```bash
pip install -r requirements.txt

# 1) download + preprocess + cache features (safe to re-run)
python prepare_data.py --config configs/default.yaml

# 2) run the benchmark (re-run the same command to RESUME after any interruption)
python run_benchmark.py --config configs/default.yaml
python run_benchmark.py --config configs/default.yaml --dry-run   # job counts only

# 3) tables, statistics, figure  ->  results/summary/
python summarize.py --results-dir results

# where do the labels live in the spectrum? (spectral label profile figure)
python spectral_profile.py --datasets cora citeseer minesweeper roman-empire

# validation: refinement greedy vs exact optimum of its surrogate on small graphs
python optimality_check.py
```

Quick test: `configs/small.yaml` (Cora, CiteSeer, Minesweeper; 2 seeds).
Sanity run: `configs/quick.yaml` (Cora + Roman-empire).
Offline run: `configs/synthetic.yaml` (planted contextual SBMs, no download needed).

## Robustness to interruption

| What | How |
|---|---|
| Downloads | written to a temp file, then renamed atomically; retried 3× |
| Processed data and features | cached in `data/processed/` and `results/cache/`, written atomically |
| Landmark sets | cached in `results/selections/*.npy`; a resumed run reuses them |
| Results | one JSON line per run in `results/results.jsonl`, `fsync`ed immediately; a truncated last line is ignored |
| Ctrl-C / SIGTERM (preemption) | stops cleanly; re-running continues where it stopped |
| Failures | logged to `results/errors.jsonl`; the run continues (`continue_on_error`) |
| Logs | console plus `results/logs/run_<timestamp>.log`, with progress % and ETA |

## Layout

```
lmbench/
  config.py        defaults + YAML merge
  data.py          download / convert / cache (Planetoid, Shchur, Platonov, OGB, CSBM)
  graph.py         normalisation, homophily, multi-hop and spectral features, PageRank
  context.py       per-(dataset, feature mode) shared state + feature cache
  splits.py        fixed stratified test split per seed
  selectors/       clags.py (C-LAGS, ours), spectral.py (LASS), design.py (leverage, V-opt, LAGS),
                   simple.py, coreset.py, labelaware.py (EL2N)
  decoders.py      MLP, GCN, GPR-GNN, label propagation (fixed hyperparameters)
  metrics.py       accuracy, macro-F1, ROC-AUC (primary = dataset standard)
  store.py         crash-safe results + selection cache
  runner.py        the resumable benchmark loop
prepare_data.py  run_benchmark.py  summarize.py  spectral_profile.py  optimality_check.py
certificate_eval.py  remove_selector.py  test_guarantee_report.py
previous_results/  full-run summary tables without C-LAGS
configs/ default.yaml  clags_only.yaml  small.yaml  quick.yaml  synthetic.yaml
paper/   main.tex  refs.bib
```

## Adding a baseline

Write `def my_sel(ctx, k, rng, **params) -> np.ndarray` (k distinct nodes from
`ctx.pool`; read labels only through `ctx.y_visible`), register it in
`lmbench/selectors/__init__.py`, and add its name to `selectors:` in the config.

## Protocol essentials

- **Fixed test set:** a stratified 30% test split per seed. Selectors choose only
  from the pool and never see test labels. Every method is scored on the same test nodes.
- **Budgets:** k = m × C for m ∈ {1, 2, 5, 10, 20}.
- **Ceiling:** the decoder trained on the whole pool (`full_pool`).
- **Fixed decoder hyperparameters:** no extra validation labels are used.
- **Primary metric:** accuracy, or ROC-AUC on binary datasets (Minesweeper, Tolokers, Questions).

## Not yet included (v0.1)

AGE, GRAIN, RIM, SGGC and LearnAL need their official code; adapt them to the
selector interface. The relaxation bound and the critical-difference diagram are
also still to do.
