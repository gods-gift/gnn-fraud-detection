"""Full-batch training for the node classifiers with early stopping on val AUPRC."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch_geometric.utils import subgraph

from .models import NodeClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TrainResult:
    model: NodeClassifier
    scores: np.ndarray      # sigmoid probability for every node
    best_epoch: int
    best_val_auprc: float
    seconds: float


def train_node_model(kind: str, x: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor,
                     masks: dict, seed: int = 0, epochs: int = 300, patience: int = 50,
                     lr: float | None = None, weight_decay: float = 5e-4, hidden: int = 64,
                     layers: int = 2, dropout: float = 0.3, residual: bool = True,
                     device: str = "cpu", verbose: bool = False) -> TrainResult:
    set_seed(seed)
    dev = torch.device(device)
    # Each Elliptic time step is its own connected component, so training only
    # needs the train-period subgraph and validation only the val-period one.
    # Same result as full-graph training, ~2x less work per epoch.
    def sub(node_mask, label_mask):
        if node_mask is None:
            return x.to(dev), edge_index.to(dev), y.to(dev), label_mask.to(dev)
        ei, _ = subgraph(node_mask, edge_index, relabel_nodes=True, num_nodes=x.shape[0])
        return (x[node_mask].to(dev), ei.to(dev), y[node_mask].to(dev),
                label_mask[node_mask].to(dev))

    x_tr, ei_tr, y_trall, tr = sub(masks.get("train_nodes"), masks["train"])
    x_va, ei_va, y_vaall, va = sub(masks.get("val_nodes"), masks["val"])

    model = NodeClassifier(kind, x.shape[1], hidden=hidden, layers=layers,
                           dropout=dropout, residual=residual).to(dev)
    lr = lr or (0.005 if kind == "gat" else 0.01)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    y_tr = y_trall[tr].float()
    n_pos = y_tr.sum().clamp(min=1)
    # Illicit is ~10% of labelled nodes: up-weight it (sqrt keeps precision sane;
    # the decision threshold is tuned on validation afterwards anyway).
    pos_weight = ((len(y_tr) - n_pos) / n_pos).sqrt()
    y_va = y_vaall[va].cpu().numpy()

    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x_tr, ei_tr)
        loss = F.binary_cross_entropy_with_logits(logits[tr], y_tr, pos_weight=pos_weight)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_score = torch.sigmoid(model(x_va, ei_va)[va]).cpu().numpy()
        ap = average_precision_score(y_va, val_score)
        if best_state is None or ap > best:  # 'is None' guards a NaN AUPRC on epoch 1
            best, best_epoch, bad = ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and epoch % 25 == 0:
            print(f"  [{kind}] epoch {epoch:3d} loss {loss.item():.4f} val AUPRC {ap:.4f}")
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(x.to(dev), edge_index.to(dev))).cpu().numpy()
    return TrainResult(model.cpu(), scores, best_epoch, best, time.perf_counter() - t0)


@torch.no_grad()
def embeddings(result: TrainResult, x: torch.Tensor, edge_index: torch.Tensor) -> np.ndarray:
    result.model.eval()
    return result.model.embed(x, edge_index).numpy()
