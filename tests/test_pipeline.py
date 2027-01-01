import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gnnfraud import data as D  # noqa: E402
from gnnfraud.graph_features import neighbour_features  # noqa: E402
from gnnfraud.metrics import best_threshold, evaluate, f1_by_timestep  # noqa: E402
from gnnfraud.models import FastDropout, NodeClassifier  # noqa: E402
from gnnfraud.train import train_node_model  # noqa: E402


@pytest.fixture(scope="module")
def syn():
    return D.make_synthetic(n_per_step=30, seed=1)


def test_splits_are_temporal_and_disjoint(syn):
    tr, va, te = syn.train_mask, syn.val_mask, syn.test_mask
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert syn.time[tr].max() < syn.time[va].min() <= syn.time[va].max() < syn.time[te].min()
    assert (syn.y[tr | va | te] >= 0).all(), "unknown labels must never be in a split"


def test_standardize_uses_train_stats_only(syn):
    z = D.standardize(syn.x, syn.train_mask)
    np.testing.assert_allclose(z[syn.train_mask].mean(0), 0, atol=1e-4)
    # changing test rows must not change the transform
    x2 = syn.x.copy()
    x2[syn.test_mask] += 100
    z2 = D.standardize(x2, syn.train_mask)
    np.testing.assert_allclose(z[syn.train_mask], z2[syn.train_mask], atol=1e-5)


def test_to_undirected():
    ei = np.array([[0, 1, 2, 2], [1, 0, 3, 2]])
    und = D.to_undirected(ei)
    pairs = set(map(tuple, und.T))
    assert pairs == {(0, 1), (1, 0), (2, 3), (3, 2)}  # dedup + no self loop


def test_feature_sets(syn):
    assert syn.features("local").shape[1] == D.N_LOCAL
    assert syn.features("all").shape[1] == D.N_LOCAL + D.N_AGG
    with pytest.raises(ValueError):
        syn.features("bogus")


def test_parse_raw_roundtrip(tmp_path):
    # 3 tx, ids out of order, one unknown
    feats = pd.DataFrame([[30, 1] + [0.1] * 165, [10, 1] + [0.2] * 165, [20, 2] + [0.3] * 165])
    feats.to_csv(tmp_path / D.FILES[0], header=False, index=False)
    pd.DataFrame({"txId1": [30, 10], "txId2": [10, 20]}).to_csv(tmp_path / D.FILES[1], index=False)
    pd.DataFrame({"txId": [10, 20, 30], "class": ["1", "unknown", "2"]}).to_csv(tmp_path / D.FILES[2], index=False)
    d = D.parse_raw(tmp_path)
    assert d.y.tolist() == [0, 1, -1]           # row order follows the features file
    assert d.time.tolist() == [1, 1, 2]
    assert d.edge_index.tolist() == [[0, 1], [1, 2]]
    assert d.x.shape == (3, 165) and np.isclose(d.x[1, 0], 0.2)


def test_neighbour_features_mean():
    x = np.array([[1.0], [3.0], [5.0]], dtype=np.float32)
    ei = np.array([[0, 1], [1, 2]])  # 0->1->2
    f = neighbour_features(x, ei)
    assert f.shape == (3, 2 + 1 + 1)
    np.testing.assert_allclose(f[1, 2], 3.0)  # node 1 neighbours: 0 and 2 -> mean 3
    np.testing.assert_allclose(f[0, :2], [0, np.log1p(1)])  # in-degree 0, out-degree 1


def test_metrics_threshold_and_eval():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.9])
    thr = best_threshold(y, s)
    m = evaluate(y, s, thr)
    assert m["f1"] == 1.0 and m["auprc"] == 1.0
    per = f1_by_timestep(y, s, np.array([1, 1, 1, 2, 2, 2]), thr)
    assert per == {1: 1.0, 2: 1.0}


def test_fast_dropout_rate_and_eval_identity():
    torch.manual_seed(0)
    d = FastDropout(0.3)
    h = torch.ones(1000, 64)
    out = d(h)
    assert abs((out == 0).float().mean().item() - 0.3) < 0.02
    assert abs(out.mean().item() - 1.0) < 0.05  # inverted-dropout scaling keeps the mean
    d.eval()
    assert torch.equal(d(h), h)


@pytest.mark.parametrize("kind", ["mlp", "gcn", "sage", "gat"])
def test_models_forward_shapes(kind):
    x = torch.randn(20, 165)
    ei = torch.randint(0, 20, (2, 50))
    m = NodeClassifier(kind, 165, hidden=16)
    assert m(x, ei).shape == (20,)
    assert m.embed(x, ei).shape == (20, 16)


def test_mlp_ignores_edges_gnn_does_not():
    torch.manual_seed(0)
    x = torch.randn(10, 165)
    ei1 = torch.tensor([[0, 1], [1, 0]])
    ei2 = torch.tensor([[2, 3, 4], [0, 0, 0]])
    for kind, should_change in [("mlp", False), ("sage", True)]:
        m = NodeClassifier(kind, 165, hidden=16).eval()
        changed = not torch.allclose(m(x, ei1), m(x, ei2))
        assert changed == should_change, kind


def test_no_edges_cross_time_steps(syn):
    """Per-period subgraph training is only valid because no edge crosses time steps."""
    src, dst = syn.edge_index
    assert (syn.time[src] == syn.time[dst]).all()


@pytest.mark.skipif(not D.CACHE.exists(), reason="real Elliptic data not downloaded")
def test_real_elliptic_invariants():
    d = D.load()
    src, dst = d.edge_index
    assert d.num_nodes == 203_769 and d.edge_index.shape[1] == 234_355
    assert (d.time[src] == d.time[dst]).all(), "subgraph training assumes this"
    assert (d.y == 1).sum() == 4_545 and (d.y == 0).sum() == 42_019
    assert d.time.min() == 1 and d.time.max() == 49
    assert d.train_mask.sum() + d.val_mask.sum() + d.test_mask.sum() == (d.y >= 0).sum()


@pytest.mark.parametrize("kind", ["sage", "gcn"])
def test_gnn_learns_on_synthetic(syn, kind):
    x, ei, y, masks = D.to_torch(syn, "all")
    res = train_node_model(kind, x, ei, y, masks, epochs=40, patience=40, seed=0)
    tm = masks["test"].numpy()
    m = evaluate(syn.y[tm], res.scores[tm], 0.5)
    assert m["roc_auc"] > 0.8, m
    assert res.scores.shape == (syn.num_nodes,)


def test_end_to_end_synthetic(tmp_path):
    from scripts.run_experiment import main
    main(["--synthetic", "--quick", "--threads", "2", "--out", str(tmp_path)])
    s = pd.read_csv(tmp_path / "summary.csv")
    assert set(s["model"]) == {"logreg", "rf", "xgb", "mlp", "xgb+graphfeat", "gcn_plain",
                               "gcn", "sage", "gat", "xgb+sage_oof"}
    assert s["test_f1_mean"].between(0, 1).all()
    for f in ["runs.csv", "summary.md", "per_timestep.csv", "model_comparison.png",
              "f1_by_timestep.png", "run_config.json"]:
        assert (tmp_path / f).exists(), f


def test_resume_skips_finished_runs(tmp_path):
    from scripts.run_experiment import main
    args = ["--synthetic", "--quick", "--threads", "2", "--out", str(tmp_path)]
    main(args)
    first = pd.read_csv(tmp_path / "summary.csv")
    n_lines = len((tmp_path / "runs_partial.jsonl").read_text().splitlines())
    main(args)  # everything is checkpointed: nothing retrains
    assert len((tmp_path / "runs_partial.jsonl").read_text().splitlines()) == n_lines
    pd.testing.assert_frame_equal(first.drop(columns=[c for c in first if c.startswith("seconds")]),
                                  pd.read_csv(tmp_path / "summary.csv").drop(
                                      columns=[c for c in first if c.startswith("seconds")]))


def test_checkpoint_discarded_when_settings_change(tmp_path):
    from scripts.run_experiment import main
    base = ["--synthetic", "--quick", "--threads", "2", "--out", str(tmp_path)]
    main(base)
    import json
    meta = json.loads((tmp_path / "checkpoint_meta.json").read_text())
    (tmp_path / "checkpoint_meta.json").write_text(json.dumps({**meta, "epochs": 999}))
    main(base)  # settings differ from the checkpoint -> must start over, not mix runs
    rows = (tmp_path / "runs_partial.jsonl").read_text().splitlines()
    assert len(rows) == len(pd.read_csv(tmp_path / "runs.csv"))


def test_synthetic_default_out_is_separate_from_real_results():
    import shutil
    from scripts.run_experiment import RESULTS, main
    real = RESULTS / "runs_partial.jsonl"
    before = real.read_bytes() if real.exists() else None
    main(["--synthetic", "--quick", "--threads", "2"])
    try:
        assert (RESULTS / "synthetic" / "summary.csv").exists()
        assert (real.read_bytes() if real.exists() else None) == before
    finally:
        shutil.rmtree(RESULTS / "synthetic", ignore_errors=True)
