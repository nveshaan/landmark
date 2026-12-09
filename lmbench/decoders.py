"""Decoders: given (graph, features, landmark labels) predict all labels.

All decoders use fixed hyperparameters (no validation labels beyond the
landmarks are ever used) so that every selector is compared on equal terms.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


def to_torch_sparse(A: sp.csr_matrix, device) -> torch.Tensor:
    coo = A.tocoo()
    idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(coo.data, dtype=torch.float32),
                                   A.shape).coalesce().to(device)


class MLP(nn.Module):
    def __init__(self, d_in, hidden, d_out, dropout):
        super().__init__()
        self.l1, self.l2, self.p = nn.Linear(d_in, hidden), nn.Linear(hidden, d_out), dropout

    def forward(self, x, A=None):
        x = F.dropout(x, self.p, self.training)
        x = F.relu(self.l1(x))
        x = F.dropout(x, self.p, self.training)
        return self.l2(x)


class GCN(nn.Module):
    """Two-layer GCN (Kipf & Welling 2017)."""

    def __init__(self, d_in, hidden, d_out, dropout):
        super().__init__()
        self.l1, self.l2, self.p = nn.Linear(d_in, hidden), nn.Linear(hidden, d_out), dropout

    def forward(self, x, A):
        x = F.dropout(x, self.p, self.training)
        x = F.relu(torch.sparse.mm(A, self.l1(x)))
        x = F.dropout(x, self.p, self.training)
        return torch.sparse.mm(A, self.l2(x))


class GPRGNN(nn.Module):
    """GPR-GNN (Chien et al. 2021): MLP then learnable polynomial filter
    sum_k gamma_k Â^k H. Signed gammas allow high-pass (heterophilous) filters."""

    def __init__(self, d_in, hidden, d_out, dropout, K=10, alpha=0.1):
        super().__init__()
        self.mlp = MLP(d_in, hidden, d_out, dropout)
        g = alpha * (1 - alpha) ** np.arange(K + 1)
        g[-1] = (1 - alpha) ** K
        self.gamma = nn.Parameter(torch.tensor(g, dtype=torch.float32))
        self.K = K

    def forward(self, x, A):
        h = self.mlp(x)
        out = self.gamma[0] * h
        for k in range(1, self.K + 1):
            h = torch.sparse.mm(A, h)
            out = out + self.gamma[k] * h
        return out


def _train_nn(model, X, A, y, train_idx, p):
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    tr = torch.as_tensor(train_idx, device=X.device)
    for _ in range(p["epochs"]):
        model.train()
        opt.zero_grad()
        F.cross_entropy(model(X, A)[tr], y[tr]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(X, A), 1).cpu().numpy()


def label_propagation(ctx, train_idx, C, alpha=0.9, iters=50):
    """Classical label propagation (Zhou et al. 2004); homophily-only decoder."""
    Y0 = np.zeros((ctx.n, C), dtype=np.float32)
    Y0[train_idx, ctx.y[train_idx]] = 1.0
    Fm = Y0.copy()
    for _ in range(iters):
        Fm = alpha * (ctx.Ahat @ Fm) + (1 - alpha) * Y0
    Fm = Fm + 1e-9
    return Fm / Fm.sum(1, keepdims=True)


class DecoderRunner:
    """Holds tensors for one context so they are moved to the device once."""

    def __init__(self, ctx, device):
        self.ctx = ctx
        self.device = device
        self.X = torch.tensor(ctx.X_dec, dtype=torch.float32, device=device)
        self.A = to_torch_sparse(ctx.Ahat, device)
        self.y = torch.tensor(ctx.y, dtype=torch.long, device=device)

    def predict(self, name: str, train_idx: np.ndarray, params: dict, seed: int) -> np.ndarray:
        C = self.ctx.num_classes
        if name == "lp":
            return label_propagation(self.ctx, train_idx, C, params["lp_alpha"], params["lp_iters"])
        torch.manual_seed(seed)
        d_in, h, dr = self.X.shape[1], params["hidden"], params["dropout"]
        if name == "mlp":
            model = MLP(d_in, h, C, dr)
        elif name == "gcn":
            model = GCN(d_in, h, C, dr)
        elif name == "gprgnn":
            model = GPRGNN(d_in, h, C, dr, params["gpr_K"], params["gpr_alpha"])
        else:
            raise KeyError(f"unknown decoder {name}")
        return _train_nn(model.to(self.device), self.X, self.A, self.y, train_idx, params)


DECODERS = ["mlp", "gcn", "gprgnn", "lp"]
