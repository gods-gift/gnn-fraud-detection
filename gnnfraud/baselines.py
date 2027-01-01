"""Graph-blind tabular baselines (each node classified from its own features)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def make_baseline(name: str, seed: int = 0, n_jobs: int = 4):
    if name == "logreg":
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5)
    if name == "rf":
        # Elliptic paper's setting: 50 trees, 50 max features
        return RandomForestClassifier(n_estimators=50, max_features=50, n_jobs=n_jobs,
                                      random_state=seed)
    if name == "xgb":
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.7, tree_method="hist",
                             eval_metric="aucpr", n_jobs=n_jobs, random_state=seed)
    raise ValueError(f"unknown baseline {name!r}")


def fit_predict(name: str, x: np.ndarray, y: np.ndarray, train_mask: np.ndarray,
                seed: int = 0, n_jobs: int = 4) -> np.ndarray:
    """Fit on training nodes, return illicit probability for every node."""
    model = make_baseline(name, seed, n_jobs)
    model.fit(x[train_mask], y[train_mask])
    return model.predict_proba(x)[:, 1]
