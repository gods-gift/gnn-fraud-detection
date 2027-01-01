# Fraud detection with graph neural networks (Elliptic Bitcoin)

Can a graph neural network find illicit Bitcoin transactions better than a strong tabular model?
This project benchmarks **GCN, GraphSAGE and GAT** against **logistic regression, random forest,
XGBoost and an MLP** on the [Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
transaction graph. It uses the temporal protocol of the original paper (Weber et al., 2019, *Anti-Money
Laundering in Bitcoin*) and runs 3 seeds per model. It also tests the two common ways of combining the
approaches: hand-crafted neighbourhood features for XGBoost, and stacking a GNN score into XGBoost.

![model comparison](results/model_comparison.png)

## Headline results

On test time steps 35-49, with the decision threshold tuned on validation steps 31-34:

| Model (all 165 features) | Illicit F1 | Precision | Recall | AUPRC |
|---|---|---|---|---|
| **XGBoost + neighbour features** (graph features) | **0.784 ± 0.015** | 0.851 | 0.727 | **0.802** |
| XGBoost + out-of-fold GraphSAGE score (hybrid) | 0.750 ± 0.015 | 0.769 | 0.732 | 0.793 |
| XGBoost (graph-blind) | 0.735 ± 0.031 | 0.738 | 0.734 | 0.792 |
| Random forest (paper setting) | 0.664 ± 0.127 | 0.645 | 0.726 | 0.768 |
| GraphSAGE (best GNN) | 0.576 ± 0.061 | 0.653 | 0.516 | 0.576 |
| MLP (same network as the GNNs, edges removed) | 0.558 ± 0.052 | 0.586 | 0.535 | 0.516 |
| GCN | 0.520 ± 0.083 | 0.559 | 0.489 | 0.497 |

What the numbers show:

1. **The graph helps, but GNNs were not the best way to use it here.** Adding 1- and 2-hop
   neighbour averages to XGBoost lifted illicit F1 from 0.735 to 0.784 and AUPRC from 0.792 to 0.802,
   and it was the best model on both feature sets. End-to-end GNNs landed 0.15-0.31 F1 below it.
2. **GNNs beat their own graph-blind twin only slightly.** GraphSAGE vs the identical MLP:
   +0.018 F1 on all features. On local features, GAT was level with the MLP (0.627 vs 0.624).
   The message passing adds a little signal. The gap to the trees is mostly a neural-net-vs-boosted-trees
   gap on tabular features, which the Elliptic paper also reports (RF 0.788 vs GCN 0.628).
3. **Using a GNN as a feature works when it is done without leakage.** Stacking an *out-of-fold*
   GraphSAGE score into XGBoost improved F1 by +0.015 and F1@0.5 from 0.800 to 0.808 on all features.
   The first, naive version fed XGBoost GraphSAGE embeddings computed on GraphSAGE's own training nodes.
   That collapsed to 0.510 F1, because training rows looked far cleaner than test rows. See
   [Bugs caught](#bugs-caught-during-the-project).
4. **Every model fails after the dark-market shutdown.** At time step 43 a major dark market closed,
   and the illicit patterns changed. The best models score F1 ~0.85 on steps 35-42 and under 0.06 on
   steps 43-49. No architecture fixes this. It is a concept-drift problem, which needs retraining on
   fresh labels (see project 02, *real-time fraud detection*, for that loop).

![F1 per time step](results/f1_by_timestep.png)

| Mean illicit F1 (all features, seed 0) | steps 35-42 | steps 43-49 |
|---|---|---|
| XGBoost | 0.855 | 0.028 |
| XGBoost + neighbour features | 0.854 | 0.021 |
| XGBoost + OOF GraphSAGE | 0.842 | 0.041 |
| GraphSAGE | 0.494 | 0.057 |
| GCN | 0.414 | 0.021 |

### Full results

Mean ± std over 3 seeds (logistic regression is deterministic, so it has 1 run). "local" = the 93
per-transaction features; "all" = local + 72 features the dataset authors pre-aggregated from
1-hop neighbours. *F1 @0.5* uses a fixed 0.5 threshold instead of the validation-tuned one.

| Features | Model | Family | Illicit F1 | Precision | Recall | AUPRC | ROC-AUC | F1 @0.5 | Train s |
|---|---|---|---|---|---|---|---|---|---|
| local | logreg | tabular | 0.405 | 0.279 | 0.736 | 0.189 | 0.836 | 0.228 | 1.3 |
| local | rf | tabular | 0.742 ± 0.011 | 0.847 ± 0.040 | 0.661 ± 0.006 | 0.747 ± 0.002 | 0.879 ± 0.001 | 0.740 ± 0.003 | 5.9 |
| local | xgb | tabular | 0.754 ± 0.013 | 0.833 ± 0.050 | 0.690 ± 0.014 | 0.778 ± 0.002 | 0.923 ± 0.001 | 0.753 ± 0.004 | 4.0 |
| local | xgb+graphfeat | graph features | **0.776 ± 0.014** | 0.840 ± 0.035 | 0.722 ± 0.002 | **0.797 ± 0.001** | **0.937 ± 0.001** | **0.785 ± 0.007** | 17.1 |
| local | mlp | tabular | 0.624 ± 0.045 | 0.553 ± 0.071 | 0.721 ± 0.009 | 0.650 ± 0.059 | 0.890 ± 0.008 | 0.551 ± 0.016 | 32.4 |
| local | gcn_plain | gnn | 0.582 ± 0.030 | 0.555 ± 0.079 | 0.621 ± 0.030 | 0.617 ± 0.032 | 0.877 ± 0.002 | 0.356 ± 0.050 | 86.0 |
| local | gcn | gnn | 0.529 ± 0.035 | 0.437 ± 0.062 | 0.680 ± 0.028 | 0.439 ± 0.074 | 0.875 ± 0.003 | 0.432 ± 0.036 | 94.6 |
| local | sage | gnn | 0.596 ± 0.061 | 0.563 ± 0.127 | 0.645 ± 0.017 | 0.601 ± 0.104 | 0.888 ± 0.005 | 0.514 ± 0.033 | 94.6 |
| local | gat | gnn | 0.627 ± 0.034 | 0.587 ± 0.061 | 0.677 ± 0.021 | 0.672 ± 0.071 | 0.894 ± 0.008 | 0.522 ± 0.052 | 152.0 |
| local | xgb+sage_oof | hybrid | 0.702 ± 0.010 | 0.693 ± 0.019 | 0.711 ± 0.002 | 0.772 ± 0.002 | 0.917 ± 0.002 | 0.745 ± 0.003 | 6.4 |
| all | logreg | tabular | 0.317 | 0.201 | 0.748 | 0.220 | 0.854 | 0.248 | 2.6 |
| all | rf | tabular | 0.664 ± 0.127 | 0.645 ± 0.254 | 0.726 ± 0.018 | 0.768 ± 0.000 | 0.898 ± 0.001 | 0.713 ± 0.013 | 9.0 |
| all | xgb | tabular | 0.735 ± 0.031 | 0.738 ± 0.066 | 0.734 ± 0.003 | 0.792 ± 0.002 | 0.929 ± 0.002 | 0.800 ± 0.005 | 11.5 |
| all | xgb+graphfeat | graph features | **0.784 ± 0.015** | 0.851 ± 0.041 | 0.727 ± 0.005 | **0.802 ± 0.001** | **0.939 ± 0.001** | 0.793 ± 0.006 | 24.3 |
| all | mlp | tabular | 0.558 ± 0.052 | 0.586 ± 0.041 | 0.535 ± 0.072 | 0.516 ± 0.112 | 0.876 ± 0.007 | 0.563 ± 0.056 | 56.3 |
| all | gcn_plain | gnn | 0.520 ± 0.083 | 0.559 ± 0.125 | 0.489 ± 0.057 | 0.497 ± 0.115 | 0.861 ± 0.009 | 0.496 ± 0.104 | 100.8 |
| all | gcn | gnn | 0.515 ± 0.032 | 0.551 ± 0.131 | 0.509 ± 0.076 | 0.517 ± 0.038 | 0.869 ± 0.005 | 0.486 ± 0.105 | 119.3 |
| all | sage | gnn | 0.576 ± 0.061 | 0.653 ± 0.064 | 0.516 ± 0.066 | 0.576 ± 0.073 | 0.887 ± 0.003 | 0.555 ± 0.017 | 111.4 |
| all | gat | gnn | 0.470 ± 0.037 | 0.543 ± 0.020 | 0.416 ± 0.048 | 0.446 ± 0.016 | 0.865 ± 0.011 | 0.503 ± 0.018 | 259.2 |
| all | xgb+sage_oof | hybrid | 0.750 ± 0.015 | 0.769 ± 0.034 | 0.732 ± 0.003 | 0.793 ± 0.001 | 0.931 ± 0.001 | **0.808 ± 0.001** | 9.8 |

More observations:

- **Thresholds tuned on 4 validation steps are fragile.** Random forest on all features has an
  AUPRC of 0.768 ± 0.000 (its ranking is stable), but its F1 swings from 0.55 to 0.80 across seeds,
  because the tuned threshold moves between 0.40 and 0.60. With a fixed 0.5 threshold it gets
  0.713 ± 0.013. Ranking metrics (AUPRC, ROC-AUC) are the fairer comparison when the label mix shifts.
- **The pre-aggregated "all" features help the trees but hurt the GNNs.** The extra 72 columns
  already encode 1-hop neighbourhood statistics, so the GNN aggregates the same information twice and
  overfits faster. GAT dropped from 0.627 to 0.470.
- **Residual connections did not help GCN here** (0.529 vs 0.582 for the plain 2-layer GCN on local
  features). On these shallow, small components (about 4k nodes per time step), over-smoothing is
  not the bottleneck.

## Setup and protocol

| | |
|---|---|
| Data | 203,769 transactions (nodes), 234,355 payment flows (edges), 49 time steps. 4,545 illicit, 42,019 licit, 157,205 unlabelled |
| Split | train steps 1-30 (26,905 labelled), validation 31-34 (2,989), test 35-49 (16,670). Illicit rate in train: 11.0% |
| Metric | illicit-class F1, the paper's metric, with the threshold chosen on validation. AUPRC and ROC-AUC as threshold-free checks |
| GNNs | 2 message-passing layers, hidden 64, input projection, LayerNorm, residual (except `gcn_plain`), dropout 0.3. Edges treated as undirected. Full-batch Adam, BCE with `pos_weight = sqrt(neg/pos)`, up to 200 epochs, early stopping on validation AUPRC (patience 30) |
| Transductive setting | Unlabelled nodes take part in message passing (standard for Elliptic). Every time step is its own connected component (a test asserts this), so test nodes never pass messages into training nodes |
| Graph features | in/out degree, and the mean local features of 1-hop and 2-hop neighbours (row-normalised adjacency, sparse matmul) |
| Hybrid | GraphSAGE score as one extra XGBoost feature. Training nodes get their score from a GraphSAGE trained on the *other* two of three blocks of training time steps (out-of-fold). Validation and test nodes get the score from the GraphSAGE trained on all training steps |
| Hardware | Windows laptop, CPU only (the GTX 1650 was busy with other projects). Full run: about 70 min |

Two engineering details made CPU training practical:

- **Per-period subgraphs.** Because no edge crosses time steps, each epoch trains on the
  train-period subgraph (123k nodes) and validates on the validation-period subgraph (13k nodes),
  instead of running the full 204k-node graph twice. The result is identical, with about 2x less work.
- **Pooled dropout masks.** On a busy CPU, torch's dropout RNG (`bernoulli_`) took about 0.5 s
  per 200k x 64 tensor and dominated each epoch. `FastDropout` samples a random window of a
  pre-generated uint8 pool instead. Together with the subgraphs, an epoch got about 3x faster.

## Bugs caught during the project

- **Label leakage in the first hybrid model.** The first hybrid model fed XGBoost the GraphSAGE embeddings of all
  nodes, including the training nodes the GNN had just fit. XGBoost learned to trust those
  near-perfect training embeddings, and test F1 collapsed to 0.510 (below plain XGBoost). It was replaced with
  out-of-fold stacking, which scored 0.750.
- **Quick runs could overwrite real results.** Smoke and synthetic runs now default to
  `results/quick/` and `results/synthetic/`.
- **Checkpoint mixing.** Runs are checkpointed so an interrupted experiment resumes, but a
  checkpoint is only reused if it was made with the same settings.
- **PowerShell 5.1 quirk** in the setup script: a failed `import torch` check would have aborted
  setup instead of installing torch.

## How to run

Everything runs from VS Code (open `gnn-fraud-detection.code-workspace`) or from PowerShell.

**One step (setup + tests + full experiment):**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

Add `-Quick` for a smoke run on the real data (1 seed, 15 epochs, results in `results/quick`).

**Step by step:**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

This creates `.venv` (reusing an installed torch, or installing the CPU wheel), installs
`requirements.txt`, downloads Elliptic from the public PyG mirror (no Kaggle login needed), and caches it to `data/elliptic.npz`.

```powershell
.venv\Scripts\python.exe -m pytest -q -W ignore tests
```

```powershell
.venv\Scripts\python.exe -u -W ignore scripts\run_experiment.py
```

Useful flags for `run_experiment.py`: `--seeds N`, `--epochs N`, `--threads N` (CPU threads; default 6),
`--device cuda` (needs a CUDA build of torch), `--quick`, `--synthetic` (a tiny generated graph, no download),
`--fresh` (discard the checkpoint and start over). Re-running the same command after an
interruption resumes from `results/runs_partial.jsonl`.

**In VS Code:**
- Terminal > Run Task: *Setup*, *Run tests*, *Run full experiment*, *Run quick experiment*, *Restart full experiment from scratch*, *Setup + tests + full experiment*.
- F5 launch configs: full experiment, quick experiment, synthetic end-to-end (about 1 min), tests.

## Layout

```
gnnfraud/
  data.py            download, parse, temporal split, standardisation (train stats only), synthetic graph for tests
  models.py          NodeClassifier: MLP / GCN / GraphSAGE / GAT on one skeleton; FastDropout
  train.py           full-batch training on per-period subgraphs, early stopping on val AUPRC
  baselines.py       logistic regression, random forest, XGBoost
  graph_features.py  degrees + 1/2-hop neighbour means (sparse)
  metrics.py         illicit F1 / precision / recall / AUPRC, val-tuned threshold, per-time-step F1
scripts/
  run_experiment.py  every model x feature set x seed -> results/ (checkpointed)
  setup.ps1, run_all.ps1
tests/test_pipeline.py   21 tests: splits, leakage guards, parser, features, models, training, end-to-end, resume
results/             summary.md/.csv, runs.csv, per_timestep.csv, plots, logs
```
