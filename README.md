# lmbench — Landmark selection for label recovery on graphs

All node labels are known. Choose **k landmark nodes** whose labels, given to a
fixed decoder, let it recover the labels of the remaining nodes as accurately as
possible, on both homophilous and heterophilous graphs.

Our method is **LASS** (Label-Aligned Spectral Sampling), in `lmbench/selectors/spectral.py`:
1. Build candidate basis vectors: graph eigenvectors from both ends of the spectrum,
   plus low- and high-pass filtered features weighted by one-feature logistic regression.
2. Pick the few vectors that capture the most label energy (greedy forward regression).
3. Seed well-conditioned landmarks for that basis (Q-DEIM, pivoted QR), plus one per class.
4. Fill the remaining budget by label-aware greedy + swaps (LAGS engine), keeping the seeds frozen.

The reconstruction error splits into a basis factor and a sampling factor,
which gives an accuracy guarantee; each run logs this certificate. Ablations:
`lass_noref`, `lass_lowfreq`. The earlier method, `lags`, is kept as a baseline.
See `paper/main.pdf` for the method, theorems with proofs, and protocol.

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
  selectors/       spectral.py (LASS, ours), design.py (leverage, V-opt, LAGS engine),
                   simple.py, coreset.py, labelaware.py (EL2N)
  decoders.py      MLP, GCN, GPR-GNN, label propagation (fixed hyperparameters)
  metrics.py       accuracy, macro-F1, ROC-AUC (primary = dataset standard)
  store.py         crash-safe results + selection cache
  runner.py        the resumable benchmark loop
prepare_data.py  run_benchmark.py  summarize.py  spectral_profile.py  optimality_check.py
configs/ default.yaml  small.yaml  quick.yaml  synthetic.yaml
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
