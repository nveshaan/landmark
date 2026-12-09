"""Dataset download, conversion to a unified format, and on-disk caching.

Every dataset is converted once to ``<data_root>/processed/<name>.npz`` holding
  X : sparse CSR node features (float32)
  y : int64 labels in [0, C)
  A : symmetric, binary, self-loop-free CSR adjacency
Downloads are atomic (temp file + rename) and retried, so an interrupted
download never leaves a corrupt file behind.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .logging_utils import get_logger

RAW_GH = "https://raw.githubusercontent.com"
YANDEX_URL = RAW_GH + "/yandex-research/heterophilous-graphs/main/data/{name}.npz"
SHCHUR_URL = RAW_GH + "/shchur/gnn-benchmark/master/data/npz/{name}.npz"

# name -> (source, source-specific id)
REGISTRY = {
    # homophilous
    "cora": ("planetoid", "Cora"),
    "citeseer": ("planetoid", "CiteSeer"),
    "pubmed": ("planetoid", "PubMed"),
    "amazon-photo": ("shchur", "amazon_electronics_photo"),
    "amazon-computers": ("shchur", "amazon_electronics_computers"),
    "coauthor-cs": ("shchur", "ms_academic_cs"),
    "coauthor-physics": ("shchur", "ms_academic_phy"),
    "ogbn-arxiv": ("ogb", "ogbn-arxiv"),
    # heterophilous (Platonov et al., ICLR 2023)
    "roman-empire": ("yandex", "roman_empire"),
    "amazon-ratings": ("yandex", "amazon_ratings"),
    "minesweeper": ("yandex", "minesweeper"),
    "tolokers": ("yandex", "tolokers"),
    "questions": ("yandex", "questions"),
    "arxiv-year": ("ogb-year", "ogbn-arxiv"),
    # synthetic contextual SBMs (no download; useful for tests / planted settings)
    "csbm-homo": ("csbm", 0.8),
    "csbm-hetero": ("csbm", 0.1),
}


@dataclass
class GraphData:
    name: str
    X: sp.csr_matrix
    y: np.ndarray
    A: sp.csr_matrix

    @property
    def num_nodes(self) -> int:
        return self.y.shape[0]

    @property
    def num_classes(self) -> int:
        return int(self.y.max()) + 1

    @property
    def is_binary(self) -> bool:
        return self.num_classes == 2


# ---------------------------------------------------------------- helpers
def download(url: str, dest: Path, retries: int = 3) -> Path:
    log = get_logger()
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            log.info("downloading %s (attempt %d)", url, attempt)
            fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=120) as resp:
                shutil.copyfileobj(resp, out)
            os.replace(tmp, dest)
            return dest
        except Exception as exc:  # noqa: BLE001
            log.warning("download failed: %s", exc)
            if os.path.exists(tmp):
                os.remove(tmp)
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not download {url}")


def _clean_adj(row: np.ndarray, col: np.ndarray, n: int) -> sp.csr_matrix:
    A = sp.coo_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(n, n)).tocsr()
    A = A + A.T
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A.astype(np.float32).tocsr()


def _relabel(y: np.ndarray) -> np.ndarray:
    _, inv = np.unique(y, return_inverse=True)
    return inv.astype(np.int64)


# ---------------------------------------------------------------- loaders
def _load_planetoid(ident: str, raw_dir: Path):
    from torch_geometric.datasets import Planetoid
    d = Planetoid(str(raw_dir / "planetoid"), ident)[0]
    X = sp.csr_matrix(d.x.numpy().astype(np.float32))
    ei = d.edge_index.numpy()
    return X, d.y.numpy(), ei[0], ei[1]


def _load_shchur(ident: str, raw_dir: Path):
    path = download(SHCHUR_URL.format(name=ident), raw_dir / "shchur" / f"{ident}.npz")
    f = np.load(path, allow_pickle=True)
    A = sp.csr_matrix((f["adj_data"], f["adj_indices"], f["adj_indptr"]), shape=tuple(f["adj_shape"]))
    X = sp.csr_matrix((f["attr_data"], f["attr_indices"], f["attr_indptr"]),
                      shape=tuple(f["attr_shape"])).astype(np.float32)
    A = A.tocoo()
    return X, f["labels"], A.row, A.col


def _load_yandex(ident: str, raw_dir: Path):
    path = download(YANDEX_URL.format(name=ident), raw_dir / "yandex" / f"{ident}.npz")
    f = np.load(path)
    X = sp.csr_matrix(f["node_features"].astype(np.float32))
    e = f["edges"]
    return X, f["node_labels"], e[:, 0], e[:, 1]


def _load_ogb(ident: str, raw_dir: Path, year_labels: bool):
    try:
        from ogb.nodeproppred import NodePropPredDataset
    except ImportError as exc:
        raise RuntimeError("pip install ogb  (needed for ogbn-arxiv / arxiv-year)") from exc
    ds = NodePropPredDataset(ident, root=str(raw_dir / "ogb"))
    g, labels = ds[0]
    X = sp.csr_matrix(g["node_feat"].astype(np.float32))
    if year_labels:  # LINKX protocol: 5 quantile bins of publication year
        year = g["node_year"].reshape(-1)
        edges = np.quantile(year, [0.2, 0.4, 0.6, 0.8])
        labels = np.digitize(year, edges)
    return X, labels.reshape(-1), g["edge_index"][0], g["edge_index"][1]


def make_csbm(h: float, n: int, num_classes: int, feat_dim: int, avg_degree: int,
              feature_signal: float, seed: int = 12345):
    """Contextual SBM with edge homophily ~h; heterophilous edges go to a fixed
    'partner' class mapping (c -> c+1 mod C), giving structured heterophily."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, num_classes, n)
    m = n * avg_degree // 2
    src = rng.integers(0, n, m)
    same = rng.random(m) < h
    target_cls = np.where(same, y[src], (y[src] + 1) % num_classes)
    by_cls = [np.flatnonzero(y == c) for c in range(num_classes)]
    dst = np.array([rng.choice(by_cls[c]) for c in target_cls])
    means = rng.normal(size=(num_classes, feat_dim))
    X = feature_signal * means[y] + rng.normal(size=(n, feat_dim))
    return sp.csr_matrix(X.astype(np.float32)), y, src, dst


# ---------------------------------------------------------------- public API
def processed_path(name: str, data_root: str) -> Path:
    return Path(data_root) / "processed" / f"{name}.npz"


def load_dataset(name: str, cfg: dict) -> GraphData:
    """Load from the processed cache; download and convert on first use."""
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset '{name}'. Known: {sorted(REGISTRY)}")
    path = processed_path(name, cfg["data_root"])
    if path.exists():
        f = np.load(path)
        X = sp.csr_matrix((f["x_data"], f["x_indices"], f["x_indptr"]), shape=tuple(f["x_shape"]))
        A = sp.csr_matrix((f["a_data"], f["a_indices"], f["a_indptr"]), shape=tuple(f["a_shape"]))
        return GraphData(name, X, f["y"], A)

    source, ident = REGISTRY[name]
    raw_dir = Path(cfg["data_root"]) / "raw"
    if source == "planetoid":
        X, y, r, c = _load_planetoid(ident, raw_dir)
    elif source == "shchur":
        X, y, r, c = _load_shchur(ident, raw_dir)
    elif source == "yandex":
        X, y, r, c = _load_yandex(ident, raw_dir)
    elif source in ("ogb", "ogb-year"):
        X, y, r, c = _load_ogb(ident, raw_dir, year_labels=(source == "ogb-year"))
    elif source == "csbm":
        X, y, r, c = make_csbm(ident, **cfg["synthetic"])
    else:
        raise ValueError(source)

    y = _relabel(np.asarray(y).reshape(-1))
    A = _clean_adj(np.asarray(r), np.asarray(c), len(y))
    X = sp.csr_matrix(X, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, x_data=X.data, x_indices=X.indices, x_indptr=X.indptr, x_shape=X.shape,
             a_data=A.data, a_indices=A.indices, a_indptr=A.indptr, a_shape=A.shape, y=y)
    os.replace(tmp, path)
    return GraphData(name, X, y, A)
