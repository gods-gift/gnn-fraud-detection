"""Elliptic Bitcoin transaction graph: download, load, temporal split, tensors.

Dataset (Weber et al., 2019, "Anti-Money Laundering in Bitcoin"):
  * 203,769 transactions (nodes), 234,355 directed payment flows (edges)
  * 49 time steps (~2 weeks each); each time step is its own connected component
  * 166 features: col 0 = time step, cols 1-93 = local tx features,
    cols 94-165 = aggregated 1-hop neighbourhood features
  * labels: 4,545 illicit, 42,019 licit, 157,205 unknown

Split follows the paper's temporal protocol: train on early time steps, test on
time steps 35-49 (we carve the last 4 training steps out as a validation set
for early stopping and threshold selection).
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "elliptic.npz"
BASE_URL = "https://data.pyg.org/datasets/elliptic"  # public mirror of the Kaggle files
FILES = ["elliptic_txs_features.csv", "elliptic_txs_edgelist.csv", "elliptic_txs_classes.csv"]

N_LOCAL = 93  # local features (time step excluded)
N_AGG = 72    # aggregated neighbourhood features

TRAIN_STEPS = range(1, 31)  # 1..30
VAL_STEPS = range(31, 35)   # 31..34
TEST_STEPS = range(35, 50)  # 35..49
DARK_MARKET_SHUTDOWN_STEP = 43


def download(raw_dir: Path = RAW_DIR) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = raw_dir / name
        if target.exists():
            continue
        url = f"{BASE_URL}/{name}.zip"
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=120) as resp:
            blob = resp.read()
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            member = next(m for m in zf.namelist() if m.endswith(name))
            target.write_bytes(zf.read(member))


@dataclass
class EllipticData:
    x: np.ndarray           # [N, 165] float32 (time step removed)
    time: np.ndarray        # [N] int, 1..49
    y: np.ndarray           # [N] int: 1 illicit, 0 licit, -1 unknown
    edge_index: np.ndarray  # [2, E] int64, directed src -> dst (payment flow)

    @property
    def num_nodes(self) -> int:
        return self.x.shape[0]

    def mask(self, steps) -> np.ndarray:
        return np.isin(self.time, list(steps)) & (self.y >= 0)

    @property
    def train_mask(self):
        return self.mask(TRAIN_STEPS)

    @property
    def val_mask(self):
        return self.mask(VAL_STEPS)

    @property
    def test_mask(self):
        return self.mask(TEST_STEPS)

    def features(self, feature_set: str) -> np.ndarray:
        if feature_set == "local":
            return self.x[:, :N_LOCAL]
        if feature_set == "all":
            return self.x
        raise ValueError(f"unknown feature set {feature_set!r} (use 'local' or 'all')")


def parse_raw(raw_dir: Path = RAW_DIR) -> EllipticData:
    feats = pd.read_csv(raw_dir / FILES[0], header=None)
    edges = pd.read_csv(raw_dir / FILES[1])
    classes = pd.read_csv(raw_dir / FILES[2])

    tx_ids = feats[0].to_numpy()
    idx = pd.Series(np.arange(len(tx_ids)), index=tx_ids)
    time = feats[1].to_numpy().astype(np.int64)
    x = feats.iloc[:, 2:].to_numpy(dtype=np.float32)
    assert x.shape[1] == N_LOCAL + N_AGG, x.shape

    cls = classes.set_index("txId")["class"].reindex(tx_ids).astype(str).to_numpy()
    y = np.full(len(tx_ids), -1, dtype=np.int64)
    y[cls == "1"] = 1  # illicit
    y[cls == "2"] = 0  # licit

    src = idx.loc[edges["txId1"].to_numpy()].to_numpy()
    dst = idx.loc[edges["txId2"].to_numpy()].to_numpy()
    edge_index = np.stack([src, dst]).astype(np.int64)
    return EllipticData(x=x, time=time, y=y, edge_index=edge_index)


def load(raw_dir: Path = RAW_DIR, cache: Path = CACHE) -> EllipticData:
    """Download if needed, parse once, then serve from a compressed cache."""
    if cache.exists():
        z = np.load(cache)
        return EllipticData(z["x"], z["time"], z["y"], z["edge_index"])
    download(raw_dir)
    data = parse_raw(raw_dir)
    np.savez_compressed(cache, x=data.x, time=data.time, y=data.y, edge_index=data.edge_index)
    return data


def standardize(x: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """Z-score using statistics from the training nodes only (no test leakage)."""
    mu = x[fit_mask].mean(0)
    sd = x[fit_mask].std(0)
    sd[sd < 1e-8] = 1.0
    return ((x - mu) / sd).astype(np.float32)


def to_undirected(edge_index: np.ndarray) -> np.ndarray:
    """Money flow is directed, but fraud signal travels both ways (who paid you,
    who you paid), so GNNs message-pass over both directions."""
    rev = edge_index[::-1]
    both = np.concatenate([edge_index, rev], axis=1)
    both = np.unique(both, axis=1)
    return both[:, both[0] != both[1]]


def to_torch(data: EllipticData, feature_set: str):
    """Return (x, edge_index, y, masks) tensors ready for a full-batch GNN."""
    fit = data.train_mask
    x = torch.from_numpy(standardize(data.features(feature_set), fit))
    ei = torch.from_numpy(to_undirected(data.edge_index))
    y = torch.from_numpy(data.y)
    masks = {k: torch.from_numpy(m) for k, m in
             (("train", fit), ("val", data.val_mask), ("test", data.test_mask),
              # every node (labelled or not) in the train / val time steps
              ("train_nodes", np.isin(data.time, list(TRAIN_STEPS))),
              ("val_nodes", np.isin(data.time, list(VAL_STEPS))))}
    return x, ei, y, masks


def make_synthetic(n_per_step: int = 60, steps: int = 49, seed: int = 0) -> EllipticData:
    """Tiny Elliptic-shaped graph (same columns, splits and label codes) for tests.

    Illicit nodes have shifted features and preferentially link to each other,
    so both tabular models and GNNs can learn something.
    """
    rng = np.random.default_rng(seed)
    n = n_per_step * steps
    time = np.repeat(np.arange(1, steps + 1), n_per_step)
    y_true = (rng.random(n) < 0.15).astype(np.int64)
    x = rng.normal(size=(n, N_LOCAL + N_AGG)).astype(np.float32)
    x[:, :10] += 1.5 * y_true[:, None]
    src, dst = [], []
    for t in range(1, steps + 1):
        nodes = np.flatnonzero(time == t)
        for _ in range(2 * n_per_step):
            a = rng.choice(nodes)
            same = nodes[y_true[nodes] == y_true[a]]
            b = rng.choice(same if rng.random() < 0.8 and len(same) > 1 else nodes)
            if a != b:
                src.append(a)
                dst.append(b)
    y = np.where(rng.random(n) < 0.6, -1, y_true)  # most nodes unlabelled, like Elliptic
    return EllipticData(x=x, time=time, y=y, edge_index=np.array([src, dst], dtype=np.int64))
