"""Metrics and figures. Macro F1 is the headline metric (accuracy hides minority-class failures)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from . import config

CLASSES = config.CLASSES


def scores(y_true, y_hat) -> dict:
    labels = np.arange(len(CLASSES))
    p, r, f, s = precision_recall_fscore_support(y_true, y_hat, labels=labels, zero_division=0)
    return {
        "acc": float(accuracy_score(y_true, y_hat)),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(f1_score(y_true, y_hat, labels=labels, average="weighted", zero_division=0)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_hat, labels=labels).tolist(),
    }


def tune_scales(probs, y_true, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0), passes=2):
    """Per-class probability scale factors fitted on the VALIDATION set only (V2 cell 19)."""
    labels = np.arange(probs.shape[1])
    f = lambda yh: f1_score(y_true, yh, labels=labels, average="macro", zero_division=0)  # noqa: E731
    scales = np.ones(probs.shape[1])
    best = f(probs.argmax(axis=1))
    for _ in range(passes):
        for k in range(probs.shape[1]):
            for g in grid:
                trial = scales.copy()
                trial[k] = g
                sc = f((probs * trial).argmax(axis=1))
                if sc > best + 1e-6:
                    best, scales = sc, trial
    return scales, float(best)


def plot_confusion(cm, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES,
                ax=axes[0], cbar=False)
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=CLASSES,
                yticklabels=CLASSES, ax=axes[1], cbar=False)
    for ax, sub in zip(axes, ("counts", "row-normalised (diagonal = recall)")):
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(sub)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class(sc: dict, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for j, (m, lab) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))):
        vals = [sc["per_class"][c][m] for c in CLASSES]
        bars = ax.bar(x + (j - 1) * 0.27, vals, 0.27, label=lab)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: list, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(7, 3.8))
    ax1.plot(ep, [h["train_loss"] for h in history], "o-", label="train loss", color="tab:red")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["val_macro_f1"] for h in history], "s-", label="val macro F1", color="tab:blue")
    ax2.plot(ep, [h["val_acc"] for h in history], "^-", label="val accuracy", color="tab:green")
    ax2.set_ylabel("Validation score")
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax1.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="lower right")
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
