"""Run every model on the Elliptic temporal split and write results/.

    python scripts/run_experiment.py            # full run (3 seeds, both feature sets)
    python scripts/run_experiment.py --quick    # smoke test on the real data -> results/quick
    python scripts/run_experiment.py --fresh    # discard checkpoint and start over

Every finished (model, features, seed) is checkpointed, so re-running the same
command after an interruption resumes automatically (if the settings match).

Outputs:
    results/runs.csv          one row per (model, feature set, seed)
    results/summary.csv/.md   mean +- std over seeds, test set
    results/per_timestep.csv  illicit F1 per test time step (seed 0)
    results/f1_by_timestep.png, results/model_comparison.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from gnnfraud import data as D  # noqa: E402
from gnnfraud.baselines import fit_predict  # noqa: E402
from gnnfraud.graph_features import neighbour_features  # noqa: E402
from gnnfraud.metrics import best_threshold, evaluate, f1_by_timestep  # noqa: E402
from gnnfraud.train import train_node_model  # noqa: E402

RESULTS = ROOT / "results"

# label -> (family, description) for the report
MODELS = {
    "logreg":       ("tabular", "Logistic regression"),
    "rf":           ("tabular", "Random forest (paper setting)"),
    "xgb":          ("tabular", "XGBoost"),
    "mlp":          ("tabular", "MLP (same net as GNNs, no edges)"),
    "xgb+graphfeat": ("graph features", "XGBoost + hand-crafted 1/2-hop neighbour features"),
    "gcn_plain":    ("gnn", "GCN, 2 layers, no residual skip"),
    "gcn":          ("gnn", "GCN + residual + LayerNorm"),
    "sage":         ("gnn", "GraphSAGE (mean) + residual"),
    "gat":          ("gnn", "GAT (4 heads) + residual"),
    "xgb+sage_oof": ("hybrid", "XGBoost on features + out-of-fold GraphSAGE score (stacking)"),
}


def score_row(name, fs, seed, scores, data, extra=None):
    y = data.y
    vm, tm = data.val_mask, data.test_mask
    thr = best_threshold(y[vm], scores[vm])  # tuned on validation, never on test
    row = {"model": name, "features": fs, "seed": seed, "family": MODELS[name][0]}
    row.update({f"test_{k}": v for k, v in evaluate(y[tm], scores[tm], thr).items()})
    row["test_f1_at_0.5"] = evaluate(y[tm], scores[tm], 0.5)["f1"]
    row["val_f1"] = evaluate(y[vm], scores[vm], thr)["f1"]
    row.update(extra or {})
    return row, thr


def oof_sage_score(data, x_t, ei_t, y_t, masks, args, n_folds=3):
    """GraphSAGE illicit score for every node, out-of-fold for training nodes."""
    train_steps = np.array(list(D.TRAIN_STEPS))
    folds = np.array_split(train_steps, n_folds)  # contiguous blocks of time steps
    full = train_node_model("sage", x_t, ei_t, y_t, masks, seed=0, epochs=args.epochs,
                            patience=args.patience, device=args.device)
    score = full.scores.copy()
    for k, held in enumerate(folds):
        held_nodes = torch.from_numpy(np.isin(data.time, held))
        m = dict(masks)
        m["train"] = masks["train"] & ~held_nodes
        m["train_nodes"] = masks["train_nodes"] & ~held_nodes
        res = train_node_model("sage", x_t, ei_t, y_t, m, seed=0, epochs=args.epochs,
                               patience=args.patience, device=args.device)
        score[held_nodes.numpy()] = res.scores[held_nodes.numpy()]
        print(f"    oof fold {k + 1}/{n_folds} (steps {held[0]}-{held[-1]}) done", flush=True)
    return score.astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 seed, few epochs, 'all' features only")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--threads", type=int, default=6,
                    help="CPU threads (the machine is shared with other projects)")
    ap.add_argument("--device", default="cpu",
                    help="'cpu' (default: GPU is shared) or 'cuda' if a CUDA torch is installed")
    ap.add_argument("--out", default=None,
                    help="output dir (default results/, results/quick or results/synthetic)")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any checkpoint in the output dir and start over")
    ap.add_argument("--resume", action="store_true",
                    help="(default behaviour, kept for compatibility) continue from the checkpoint")
    ap.add_argument("--synthetic", action="store_true",
                    help="use a tiny generated graph instead of Elliptic (for tests)")
    args = ap.parse_args(argv)
    if args.quick:
        args.seeds, args.epochs, args.patience = 1, 15, 15
    torch.set_num_threads(args.threads)
    if args.out is None:  # never let a smoke/synthetic run overwrite the real results
        args.out = str(RESULTS / ("synthetic" if args.synthetic else "quick" if args.quick else ""))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    data = D.make_synthetic() if args.synthetic else D.load()
    print(f"nodes {data.num_nodes:,}  edges {data.edge_index.shape[1]:,}  "
          f"train/val/test labelled {data.train_mask.sum():,}/{data.val_mask.sum():,}/"
          f"{data.test_mask.sum():,}  illicit rate (train) "
          f"{data.y[data.train_mask].mean():.3f}")

    feature_sets = ["all"] if args.quick else ["local", "all"]
    seeds = list(range(args.seeds))
    tr = data.train_mask
    y_np = np.where(data.y < 0, 0, data.y)  # unknowns are never in a fit mask
    te = data.test_mask

    # Checkpointing: every finished (model, features, seed) is appended to
    # runs_partial.jsonl, so an interrupted run resumes where it stopped. Runs
    # are only reused if they were made with the same settings.
    ckpt = out / "runs_partial.jsonl"
    meta_file = out / "checkpoint_meta.json"
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    meta = {"epochs": args.epochs, "patience": args.patience, "synthetic": args.synthetic,
            "num_nodes": int(data.num_nodes)}
    if ckpt.exists() and not args.fresh:
        old = json.loads(meta_file.read_text()) if meta_file.exists() else None
        if old != meta:
            print(f"checkpoint settings {old} != current {meta}: starting over")
            args.fresh = True
    if args.fresh:
        for f in [ckpt, *cache.glob("*.npy")]:
            f.unlink(missing_ok=True)
    meta_file.write_text(json.dumps(meta))
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["model"], r["features"], r["seed"])] = r
        print(f"resuming: {len(done)} runs already finished")

    def run(name, fs, seed, fit):
        """fit() -> (scores, extra). Skips work already in the checkpoint."""
        key = (name, fs, seed)
        if key in done:
            return done[key]
        scores, extra = fit()
        row, thr = score_row(name, fs, seed, scores, data, extra)
        row["per_step"] = (f1_by_timestep(data.y[te], scores[te], data.time[te], thr)
                           if seed == 0 else None)
        with ckpt.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        done[key] = row
        return row

    def report(name, fs):
        f1s = [r["test_f1"] for (m, f, s), r in done.items() if m == name and f == fs and s in seeds]
        print(f"  {name:14s} test F1 {np.mean(f1s):.3f}", flush=True)

    def timed(fn):
        t0 = time.perf_counter()
        s = fn()
        return s, {"seconds": time.perf_counter() - t0}

    def train(name, seed):
        kind = "gcn" if name == "gcn_plain" else name
        return train_node_model(kind, x_t, ei_t, y_t, masks, seed=seed,
                                epochs=args.epochs, patience=args.patience,
                                residual=(name != "gcn_plain"), device=args.device)

    graph_feats = neighbour_features(data.features("local"), data.edge_index)

    for fs in feature_sets:
        x_np = D.standardize(data.features(fs), tr)
        x_t, ei_t, y_t, masks = D.to_torch(data, fs)
        print(f"\n=== feature set: {fs} ({x_np.shape[1]} features) ===")

        # --- graph-blind tabular baselines -----------------------------------
        for name in ["logreg", "rf", "xgb"]:
            for seed in (seeds if name != "logreg" else [0]):
                run(name, fs, seed, lambda: timed(
                    lambda: fit_predict(name, x_np, y_np, tr, seed, n_jobs=args.threads)))
            report(name, fs)

        # --- non-learned graph features --------------------------------------
        xg = np.hstack([x_np, D.standardize(graph_feats, tr)])
        for seed in seeds:
            run("xgb+graphfeat", fs, seed, lambda: timed(
                lambda: fit_predict("xgb", xg, y_np, tr, seed, n_jobs=args.threads)))
        report("xgb+graphfeat", fs)

        # --- MLP + GNNs -------------------------------------------------------
        for name in ["mlp", "gcn_plain", "gcn", "sage", "gat"]:
            for seed in seeds:
                def fit():
                    res = train(name, seed)
                    return res.scores, {"seconds": res.seconds, "best_epoch": res.best_epoch}
                run(name, fs, seed, fit)
            report(name, fs)

        # --- hybrid: stack an out-of-fold GraphSAGE score into XGBoost --------
        # Feeding XGBoost a GNN output computed on the GNN's own training nodes
        # leaks labels (train rows look far cleaner than test rows). So each
        # training node gets its score from a GraphSAGE that never saw it
        # (3 folds of training time steps); val/test nodes get the score of
        # the GraphSAGE trained on all training steps (the seed-0 run above).
        oof_file = cache / f"sage_oof_score_{fs}.npy"
        if not all(("xgb+sage_oof", fs, s) in done for s in seeds):
            if not oof_file.exists():
                np.save(oof_file, oof_sage_score(data, x_t, ei_t, y_t, masks, args))
            xh = np.hstack([x_np, np.load(oof_file)[:, None]])
            for seed in seeds:
                run("xgb+sage_oof", fs, seed, lambda: timed(
                    lambda: fit_predict("xgb", xh, y_np, tr, seed, n_jobs=args.threads)))
        report("xgb+sage_oof", fs)

    keys = [k for k in done if k[1] in feature_sets and k[2] in seeds]
    rows = [{k: v for k, v in done[k].items() if k != "per_step"} for k in keys]
    per_step = {(k[0], k[1]): {int(t): v for t, v in done[k]["per_step"].items()}
                for k in keys if k[2] == 0 and done[k].get("per_step")}
    write_outputs(out, rows, per_step, args, time.perf_counter() - t_start)


def write_outputs(out: Path, rows, per_step, args, seconds):
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)

    metrics = ["test_f1", "test_precision", "test_recall", "test_auprc", "test_roc_auc",
               "test_f1_at_0.5", "seconds"]
    g = runs.groupby(["features", "model"], sort=False)
    summary = g[metrics].mean().add_suffix("_mean").join(g[metrics].std().add_suffix("_std"))
    summary["n_seeds"] = g.size()
    summary = summary.reset_index()
    summary["family"] = summary["model"].map(lambda m: MODELS[m][0])
    summary["description"] = summary["model"].map(lambda m: MODELS[m][1])
    summary.to_csv(out / "summary.csv", index=False)

    lines = ["| Features | Model | Family | Illicit F1 | Precision | Recall | AUPRC | ROC-AUC | F1 @0.5 | Train s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        def ms(k, d=3):
            s = r[f"{k}_std"]
            return f"{r[f'{k}_mean']:.{d}f}" + ("" if pd.isna(s) or s == 0 else f" ± {s:.{d}f}")
        lines.append(f"| {r['features']} | {r['model']} | {r['family']} | {ms('test_f1')} | "
                     f"{ms('test_precision')} | {ms('test_recall')} | {ms('test_auprc')} | "
                     f"{ms('test_roc_auc')} | {ms('test_f1_at_0.5')} | {r['seconds_mean']:.1f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    ps = pd.DataFrame({f"{m}|{fs}": v for (m, fs), v in per_step.items()})
    ps.index.name = "time_step"
    ps.to_csv(out / "per_timestep.csv")

    (out / "run_config.json").write_text(json.dumps(
        {**vars(args), "total_seconds": round(seconds, 1), "torch": torch.__version__}, indent=2))
    make_plots(out, summary, ps)
    print("\n" + "\n".join(lines))
    print(f"\nwrote {out}  (total {seconds/60:.1f} min)")


def make_plots(out: Path, summary: pd.DataFrame, ps: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"tabular": "#6b7280", "graph features": "#d97706", "gnn": "#2563eb", "hybrid": "#059669"}
    fs_list = list(dict.fromkeys(summary["features"]))
    fig, axes = plt.subplots(1, len(fs_list), figsize=(6.5 * len(fs_list), 4.6), squeeze=False)
    for ax, fs in zip(axes[0], fs_list):
        s = summary[summary["features"] == fs].sort_values("test_f1_mean")
        ax.barh(s["model"], s["test_f1_mean"], xerr=s["test_f1_std"].fillna(0),
                color=[colors[f] for f in s["family"]], capsize=3)
        for yv, (v, e) in enumerate(zip(s["test_f1_mean"], s["test_f1_std"].fillna(0))):
            ax.text(v + e + 0.015, yv, f"{v:.3f}", va="center", fontsize=8)  # right of error bar
        ax.set_xlim(0, 1)
        ax.set_title(f"Test illicit F1 ({fs} features)")
        ax.grid(axis="x", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, colors.keys(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "model_comparison.png", dpi=150)
    plt.close(fig)

    fs = "all" if any(c.endswith("|all") for c in ps.columns) else fs_list[0]
    pick = [m for m in ["rf", "xgb", "xgb+graphfeat", "xgb+sage_oof", "gcn_plain", "sage", "gat"] if f"{m}|{fs}" in ps]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for m in pick:
        ax.plot(ps.index, ps[f"{m}|{fs}"], marker="o", ms=3, label=m)
    ax.axvline(D.DARK_MARKET_SHUTDOWN_STEP, color="red", ls="--", lw=1)
    ax.text(D.DARK_MARKET_SHUTDOWN_STEP + 0.2, 0.95, "dark market\nshutdown", color="red", fontsize=8, va="top")
    ax.set_xlabel("time step (test period)")
    ax.set_ylabel("illicit F1")
    ax.set_ylim(0, 1)
    ax.set_title(f"Illicit F1 per time step ({fs} features, seed 0)")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "f1_by_timestep.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
