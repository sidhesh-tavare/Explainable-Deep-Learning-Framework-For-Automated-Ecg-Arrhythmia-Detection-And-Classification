"""One experiment = one config -> one run folder + one row in results/experiments.csv.

Run folder layout (results/runs/<run_id>/):
    config.yaml        the fully resolved config (defaults + YAML + CLI overrides)
    metrics.json       val/test scores, per class, confusion matrix, split info
    history.csv        per-epoch train loss / val macro F1 / val acc / lr
    predictions.npz    y_true, probs for val and test (for later XAI / plots without retraining)
    model.keras        best weights (git-ignored)
    figures/           confusion matrix, per-class scores, training curves
Smoke runs (--smoke) go to results/smoke/ and results/smoke_experiments.csv, never to the main log.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from . import config
from .data.preprocess import load_dataset
from .data.splits import PROTOCOL, ds1_cv_folds, make_split
from .evaluate import plot_confusion, plot_history, plot_per_class, scores, tune_scales
from .train import train
from .utils import append_csv_row, make_run_id, save_json, set_seeds

# Bump when a default that changes results is changed, and say why in docs/experiment_log.md.
# v0: val_mode=records, rr_set=basic, rr_units=0 (first runs, 2026-11-11 morning)
# v1: val_mode=beats, rr_set=extended, rr_units=16, rr_logreg baseline added
# v2: val_mode=cv (3-fold record-wise CV on DS1 picks the epoch count; constant LR; retrain on all DS1)
PIPELINE_VERSION = "v2"

DEFAULTS = {
    "name": None,              # defaults to the YAML file stem
    "arch": "cnn",             # cnn | cnn_lstm | resnet | rr_logreg (RR-only logistic regression)
    "use_rr": False,
    "rr_set": "extended",      # basic = 3 RR features | extended = + pre/local, post/pre (since 2026-11-11)
    "rr_units": 16,            # RR branch Dense units; 0 = direct concat (the first runs used 0)
    "split": "ds",             # random (intra-patient) | ds (inter-patient DS1/DS2)
    "val_mode": "cv",          # ds only: beats = stratified 20% of DS1 beats | records = 4 whole DS1 records
                               #          | cv = record-wise k-fold on DS1 picks the epoch count, retrain on all DS1
    "cv_folds": 3,
    "val_records": None,       # ds + val_mode=records only; None = choose deterministically
    "seed": config.SEED,
    "lr": 5e-4,
    "clipnorm": 1.0,
    "bn_momentum": 0.9,
    "class_weights": "sqrt",   # sqrt | balanced | none
    "augment": False,
    "batch_size": 128,
    "epochs": 30,              # max epochs (normal mode) / epochs tracked per CV fold (cv mode)
    "patience": 8,             # stop after this many epochs without val macro-F1 improvement
    "lr_patience": 3,          # halve LR after every 3 epochs without improvement
    "min_lr": 1e-5,
    "tune_scales": False,      # fit per-class probability scales on val (reported separately)
    "deterministic": False,
    "notes": "",
}


def load_config(path=None, overrides: dict | None = None) -> dict:
    import yaml

    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f) or {})
        if not cfg.get("name"):
            cfg["name"] = Path(path).stem
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    if not cfg["name"]:
        cfg["name"] = f"{cfg['arch']}{'_rr' if cfg['use_rr'] else ''}_{cfg['split']}"
    return cfg


def _subsample(idx, n, rng):
    return np.sort(rng.choice(idx, size=min(n, len(idx)), replace=False))


def _cv_then_retrain(cfg, data, split, log):
    """Record-wise cross-validation on DS1 to choose the NUMBER OF EPOCHS, then retrain on all of DS1.

    1. Split the DS1 records into k folds of whole patients (splits.ds1_cv_folds).
    2. For each fold: train on the other folds for cfg['epochs'] epochs (constant LR, no early stop)
       and record the held-out-patient macro F1 after every epoch.
    3. Average the k curves; the epoch with the highest mean = E.
    4. Train a fresh model on ALL DS1 beats for exactly E epochs; that model is tested once on DS2.
    Validation is therefore patient-independent AND covers every DS1 patient once.
    """
    ds1_idx = split["train"]
    folds = ds1_cv_folds(data["record"][ds1_idx], data["y"][ds1_idx], k=cfg["cv_folds"],
                         records=sorted(set(np.unique(data["record"][ds1_idx]).tolist())))
    curves = []
    for i, fold in enumerate(folds, start=1):
        in_fold = np.isin(data["record"][ds1_idx], fold)
        fs = {"train": ds1_idx[~in_fold], "val": ds1_idx[in_fold], "test": np.array([], dtype=int)}
        vc = np.bincount(data["y"][fs["val"]], minlength=len(config.CLASSES)).tolist()
        log(f"  CV fold {i}/{len(folds)}: held-out records {fold}  val beats {vc}")
        set_seeds(cfg["seed"], cfg["deterministic"])
        o = train(cfg, data, fs, log=log, fixed_schedule=True)
        curves.append([h["val_macro_f1"] for h in o["history"]])
    mean = np.nanmean(np.array(curves, dtype=float), axis=0)
    best = int(np.nanargmax(mean)) + 1
    log("  CV mean held-out macro-F1 per epoch: " + " ".join(f"{v:.3f}" for v in mean))
    log(f"  -> chosen number of epochs: {best} (mean held-out macro-F1 {mean[best - 1]:.4f}); retraining on all DS1")
    set_seeds(cfg["seed"], cfg["deterministic"])
    out = train({**cfg, "epochs": best}, data, split, log=log, fixed_schedule=True)
    out["val_macro_f1"] = float(mean[best - 1])
    out["best_epoch"] = best
    return out, {"folds": folds, "curves": curves, "mean_curve": mean.tolist(), "chosen_epochs": best}


def _plot_cv(cv, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (c, f) in enumerate(zip(cv["curves"], cv["folds"]), start=1):
        ax.plot(range(1, len(c) + 1), c, alpha=0.6, label=f"fold {i}: {f}")
    m = cv["mean_curve"]
    ax.plot(range(1, len(m) + 1), m, "k-o", ms=3, lw=2, label="mean")
    ax.axvline(cv["chosen_epochs"], color="tab:red", ls="--", label=f"chosen = {cv['chosen_epochs']} epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Held-out-patient macro F1")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=6.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(cfg: dict, data: dict | None = None, smoke: bool = False, results_dir: Path | None = None,
        log=print) -> dict:
    import yaml

    results_dir = Path(results_dir or config.RESULTS_DIR)
    cfg = copy.deepcopy(cfg)
    if smoke:
        cfg.update(epochs=1, patience=1)
    set_seeds(cfg["seed"], cfg["deterministic"])
    data = data if data is not None else load_dataset()

    split = make_split(cfg["split"], data, seed=cfg["seed"], val_records=cfg["val_records"],
                       val_mode=cfg["val_mode"])
    if smoke:
        rng = np.random.RandomState(cfg["seed"])
        split = {**split, "train": _subsample(split["train"], 2000, rng),
                 "val": _subsample(split["val"], 600, rng), "test": _subsample(split["test"], 600, rng)}
    protocol = PROTOCOL[cfg["split"]]

    run_id = make_run_id(cfg["name"], cfg["seed"])
    base = results_dir / ("smoke" if smoke else "runs")
    run_dir = base / run_id
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    counts = {k: np.bincount(data["y"][split[k]], minlength=len(config.CLASSES)).tolist()
              for k in ("train", "val", "test")}
    log(f"Run {run_id}  [{protocol}]  arch={cfg['arch']} use_rr={cfg['use_rr']}")
    log(f"  beats per class {config.CLASSES}: " + "  ".join(f"{k}={v}" for k, v in counts.items()))
    if split["val_records"]:
        log(f"  validation records (DS1): {split['val_records']}")

    cv = None
    if cfg["split"] == "ds" and cfg["val_mode"] == "cv" and cfg["arch"] != "rr_logreg":
        out, cv = _cv_then_retrain(cfg, data, split, log)
    else:
        out = train(cfg, data, split, log=log)
    y_val = data["y"][split["val"]].astype(np.int64)
    y_test = data["y"][split["test"]].astype(np.int64)
    test = scores(y_test, out["probs_test"].argmax(axis=1))
    val = scores(y_val, out["probs_val"].argmax(axis=1)) if len(y_val) else None
    metrics = {
        "run_id": run_id, "protocol": protocol, "config": cfg, "smoke": smoke,
        "params": out["params"], "best_epoch": out["best_epoch"],
        "epochs_run": out["epochs_run"], "seconds": round(out["seconds"], 1),
        "class_weights": out["class_weights"], "split_counts": counts,
        "val_records": split["val_records"], "val": val, "test": test, "cv": cv,
    }
    if cfg["tune_scales"] and len(y_val):
        sc, val_tuned = tune_scales(out["probs_val"], y_val)
        metrics["scales"] = sc
        metrics["val_macro_f1_tuned"] = val_tuned
        metrics["test_tuned"] = scores(y_test, (out["probs_test"] * sc).argmax(axis=1))

    save_json(metrics, run_dir / "metrics.json")
    import pandas as pd

    pd.DataFrame(out["history"]).to_csv(run_dir / "history.csv", index=False)
    np.savez_compressed(run_dir / "predictions.npz", val_idx=split["val"], test_idx=split["test"],
                        y_val=y_val, y_test=y_test, probs_val=out["probs_val"], probs_test=out["probs_test"])
    if out["model"] is not None:
        out["model"].save(run_dir / "model.keras")
    else:
        import pickle

        with open(run_dir / "model.pkl", "wb") as f:
            pickle.dump(out["sk_model"], f)

    title = f"{cfg['name']} ({protocol})"
    plot_confusion(test["confusion_matrix"], run_dir / "figures" / "confusion_matrix.png", title)
    plot_per_class(test, run_dir / "figures" / "per_class_scores.png", title)
    if out["history"] and len(y_val):
        plot_history(out["history"], run_dir / "figures" / "training_curves.png", title)
    if cv is not None:
        _plot_cv(cv, run_dir / "figures" / "cv_curves.png", f"{title}: record-wise CV on DS1")

    row = {
        "run_id": run_id, "name": cfg["name"], "arch": cfg["arch"], "use_rr": cfg["use_rr"],
        "split": cfg["split"], "protocol": protocol,
        "val_mode": cfg["val_mode"] if cfg["split"] == "ds" else "random",
        "rr_set": cfg["rr_set"] if (cfg["use_rr"] or cfg["arch"] == "rr_logreg") else "",
        "rr_units": cfg["rr_units"] if cfg["use_rr"] else "",
        "seed": cfg["seed"], "params": metrics["params"],
        "best_epoch": out["best_epoch"], "epochs_run": out["epochs_run"], "seconds": metrics["seconds"],
        "val_macro_f1": round(out["val_macro_f1"], 4), "test_acc": round(test["acc"], 4),
        "test_macro_f1": round(test["macro_f1"], 4),
    }
    for c in config.CLASSES:
        pc = test["per_class"][c]
        row.update({f"P_{c}": round(pc["precision"], 4), f"R_{c}": round(pc["recall"], 4),
                    f"F1_{c}": round(pc["f1"], 4)})
    row["test_macro_f1_tuned"] = round(metrics["test_tuned"]["macro_f1"], 4) if "test_tuned" in metrics else ""
    row["notes"] = cfg["notes"]
    row["version"] = PIPELINE_VERSION
    append_csv_row(row, results_dir / ("smoke_experiments.csv" if smoke else "experiments.csv"))

    log(f"  TEST [{protocol}]  acc {test['acc']:.4f}  macro-F1 {test['macro_f1']:.4f}  " +
        "  ".join(f"F1_{c} {test['per_class'][c]['f1']:.3f}" for c in config.CLASSES))
    log(f"  saved to {run_dir}")
    return metrics
