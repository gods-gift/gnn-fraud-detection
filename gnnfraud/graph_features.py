"""Hand-crafted (non-learned) graph features, the classic alternative to a GNN.

For every node: in/out degree, and the mean of the local features of its
1-hop and 2-hop neighbours (undirected). Plugging these into XGBoost tells us
how much of a GNN's gain is just "look at your neighbours".
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .data import to_undirected


def _row_normalize(a: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(a.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=np.float64), where=deg > 0)
    return sp.diags(inv) @ a


def neighbour_features(x_local: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    n = x_local.shape[0]
    src, dst = edge_index
    out_deg = np.bincount(src, minlength=n)
    in_deg = np.bincount(dst, minlength=n)

    und = to_undirected(edge_index)
    a = sp.csr_matrix((np.ones(und.shape[1]), (und[0], und[1])), shape=(n, n))
    p = _row_normalize(a)
    hop1 = p @ x_local
    hop2 = p @ hop1
    deg = np.stack([np.log1p(in_deg), np.log1p(out_deg)], axis=1)
    return np.hstack([deg, hop1, hop2]).astype(np.float32)
