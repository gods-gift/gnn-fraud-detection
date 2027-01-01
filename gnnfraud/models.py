"""Node classifiers: an MLP (graph-blind control) and three GNNs.

All share the same skeleton (input -> L hidden layers -> 1 logit) so the only
thing that changes between them is how a node mixes in its neighbours.
`embed()` returns the last hidden layer, reused by the hybrid GNN+XGBoost model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class FastDropout(nn.Module):
    """Dropout that draws its mask from a pre-generated random pool.

    On a busy Windows CPU, torch's per-call RNG (bernoulli_) cost ~0.5 s for a
    200k x 64 tensor and dominated each epoch. Sampling a random window of a
    fixed uint8 pool is ~10x cheaper and statistically fine for regularisation.
    """

    def __init__(self, p: float):
        super().__init__()
        self.p = p
        self.register_buffer("pool", torch.empty(0, dtype=torch.uint8), persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0:
            return h
        n = h.numel()
        if self.pool.numel() < 2 * n:
            self.pool = torch.randint(0, 256, (2 * n,), dtype=torch.uint8, device=h.device)
        off = int(torch.randint(0, self.pool.numel() - n + 1, (1,)))
        cut = int(round(self.p * 256))
        keep = self.pool[off:off + n].view_as(h) >= cut
        return h * keep / (1.0 - cut / 256)  # exact keep rate of the 8-bit draw


class NodeClassifier(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.3, heads: int = 4, residual: bool = True):
        super().__init__()
        self.kind, self.residual = kind, residual
        self.drop = FastDropout(dropout)
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        self.inp = nn.Linear(in_dim, hidden)  # shared input projection (also the skip path)
        for _ in range(layers):
            self.convs.append(self._layer(kind, hidden, heads))
            self.norms.append(nn.LayerNorm(hidden))
        self.head = nn.Linear(hidden, 1)

    @staticmethod
    def _layer(kind: str, hidden: int, heads: int) -> nn.Module:
        if kind == "mlp":
            return nn.Linear(hidden, hidden)
        if kind == "gcn":
            return GCNConv(hidden, hidden)  # not cached: train/eval use different subgraphs
        if kind == "sage":
            return SAGEConv(hidden, hidden, aggr="mean")
        if kind == "gat":
            assert hidden % heads == 0
            return GATConv(hidden, hidden // heads, heads=heads, dropout=0.1)
        raise ValueError(f"unknown model kind {kind!r}")

    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.inp(x))
        for conv, norm in zip(self.convs, self.norms):
            h_in = h
            h = self.drop(h)
            h = conv(h) if self.kind == "mlp" else conv(h, edge_index)
            h = F.relu(norm(h))
            if self.residual:
                h = h + h_in
        return h

    def forward(self, x, edge_index):
        h = self.embed(x, edge_index)
        h = self.drop(h)
        return self.head(h).squeeze(-1)
