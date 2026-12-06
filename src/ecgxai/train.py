"""Training loop (ported from V2 `run_experiment`, report "V2: Step-by-step Improvements").

Rules that the report states and that must not change silently:
  * the best epoch is chosen on VALIDATION macro F1 (not validation loss);
  * class weights are computed on the TRAINING partition only;
  * the test set is only predicted once, after training, with the best weights.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from . import config
from .models import build_model


def class_weights(y_train, n_classes=len(config.CLASSES), scheme="sqrt"):
    """balanced: w_c = N / (K * n_c);  sqrt: sqrt of balanced (report Table 7);  none: all 1."""
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    if scheme == "none":
        return np.ones(n_classes)
    balanced = len(y_train) / (n_classes * np.maximum(counts, 1))
    if scheme == "balanced":
        return balanced
    if scheme == "sqrt":
        return np.sqrt(balanced)
    raise ValueError(f"Unknown class-weight scheme '{scheme}'")


def augment(X, rng):
    """Light augmentation adapted from V2 for z-scored (not zero-padded) beats:
    amplitude x U(0.9, 1.1), Gaussian noise sigma 0.05 (z-score units), shift of -3..+3 samples (edge repeat).
    Off by default: in V2 it lowered macro F1 (E4)."""
    n, L = X.shape
    out = X * rng.uniform(0.9, 1.1, size=(n, 1)).astype("float32")
    out = out + rng.normal(0, 0.05, size=X.shape).astype("float32")
    shifts = rng.randint(-3, 4, size=n)
    res = out.copy()
    for s in range(-3, 4):
        idx = np.where(shifts == s)[0]
        if len(idx) == 0 or s == 0:
            continue
        if s > 0:
            res[idx, s:] = out[idx, :-s]
            res[idx, :s] = out[idx, :1]
        else:
            res[idx, :s] = out[idx, -s:]
            res[idx, s:] = out[idx, -1:]
    return res.astype("float32")


def rr_matrix(data, idx, rr_set="extended"):
    """RR inputs. basic = [pre, post, local] / record mean RR.
    extended = basic + [pre / local, post / pre]: prematurity relative to the CURRENT rhythm and the
    compensatory-pause ratio. These do not depend on the whole-record mean, which is distorted in
    records with long pauses (e.g. 232, where N beats sit at 1.85x the record mean)."""
    rr = data["rr"][idx]
    if rr_set == "basic":
        return rr
    if rr_set == "extended":
        return np.c_[rr, rr[:, 0] / rr[:, 2], rr[:, 1] / rr[:, 0]].astype("float32")
    raise ValueError(f"Unknown rr_set '{rr_set}' (use 'basic' or 'extended')")


def model_inputs(data, idx, use_rr, X_override=None, rr_set="extended"):
    X = (data["X"][idx] if X_override is None else X_override)[..., None]
    return [X, rr_matrix(data, idx, rr_set)] if use_rr else X


def train_rr_logreg(cfg: dict, data: dict, split: dict, log=print) -> dict:
    """RR-only baseline: multinomial logistic regression on the RR features (no waveform).
    Shows how much the timing alone can do; added after it beat the deep models on S beats."""
    from sklearn.linear_model import LogisticRegression

    tr, va, te = split["train"], split["val"], split["test"]
    y_tr = data["y"][tr].astype(np.int64)
    w = class_weights(y_tr, len(config.CLASSES), cfg["class_weights"])
    start = time.time()
    clf = LogisticRegression(max_iter=3000)
    clf.fit(rr_matrix(data, tr, cfg["rr_set"]), y_tr, sample_weight=w[y_tr])
    if len(va):
        probs_val = clf.predict_proba(rr_matrix(data, va, cfg["rr_set"]))
        val_f1 = macro_f1(data["y"][va], probs_val.argmax(axis=1))
    else:
        probs_val, val_f1 = np.zeros((0, len(config.CLASSES))), float("nan")
    log(f"  logistic regression on RR ({cfg['rr_set']}): val macro-F1 {val_f1:.4f}")
    return {"model": None, "sk_model": clf, "history": [], "best_epoch": 0, "epochs_run": 0,
            "val_macro_f1": val_f1, "seconds": time.time() - start, "class_weights": w,
            "params": int(clf.coef_.size + clf.intercept_.size),
            "probs_val": probs_val, "probs_test": clf.predict_proba(rr_matrix(data, te, cfg["rr_set"]))}


def macro_f1(y_true, y_hat, n_classes=len(config.CLASSES)):
    return f1_score(y_true, y_hat, labels=np.arange(n_classes), average="macro", zero_division=0)


def set_lr(model, lr):
    model.optimizer.learning_rate.assign(lr)


def train(cfg: dict, data: dict, split: dict, log=print, fixed_schedule: bool = False) -> dict:
    """Train one model. `cfg` keys: arch, use_rr, lr, clipnorm, bn_momentum, class_weights,
    augment, batch_size, epochs, patience, lr_patience, min_lr, seed.

    fixed_schedule=False (default): best epoch on val macro F1, LR halving, early stopping.
    fixed_schedule=True: train exactly cfg['epochs'] epochs at a constant LR, keep the FINAL weights,
    and only *record* val macro F1 per epoch (val may be empty). Used by record-wise cross-validation,
    where the folds pick the epoch count and the final model is retrained on all of DS1 for that many epochs.
    """
    if cfg["arch"] == "rr_logreg":
        return train_rr_logreg(cfg, data, split, log)
    from tensorflow import keras

    keras.backend.clear_session()
    n_classes = len(config.CLASSES)
    tr, va, te = split["train"], split["val"], split["test"]
    y_tr, y_va = data["y"][tr].astype(np.int64), data["y"][va].astype(np.int64)
    rs = cfg["rr_set"]

    model = build_model(cfg["arch"], data["X"].shape[1], n_classes=n_classes, bn_momentum=cfg["bn_momentum"],
                        use_rr=cfg["use_rr"], n_rr=rr_matrix(data, tr[:1], rs).shape[1], rr_units=cfg["rr_units"])
    opt_args = {"clipnorm": cfg["clipnorm"]} if cfg.get("clipnorm") else {}
    model.compile(optimizer=keras.optimizers.Adam(cfg["lr"], **opt_args),
                  loss="sparse_categorical_crossentropy")

    w = class_weights(y_tr, n_classes, cfg["class_weights"])
    sample_w = w[y_tr].astype("float32")
    rng = np.random.RandomState(cfg["seed"])
    has_val = len(va) > 0
    x_val = model_inputs(data, va, cfg["use_rr"], rr_set=rs) if has_val else None
    present = np.unique(y_va)                          # macro F1 over the classes that exist in this val set

    lr = cfg["lr"]
    best_f1, best_epoch, best_weights, wait = -1.0, 0, None, 0
    history = []
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        X_epoch = augment(data["X"][tr], rng) if cfg.get("augment") else None
        hist = model.fit(model_inputs(data, tr, cfg["use_rr"], X_epoch, rr_set=rs), y_tr, sample_weight=sample_w,
                         batch_size=cfg["batch_size"], epochs=1, shuffle=True, verbose=0)
        if has_val:
            val_hat = model.predict(x_val, batch_size=1024, verbose=0).argmax(axis=1)
            vf = f1_score(y_va, val_hat, labels=present, average="macro", zero_division=0)
            va_acc = accuracy_score(y_va, val_hat)
        else:
            vf, va_acc = float("nan"), float("nan")
        improved = has_val and vf > best_f1
        history.append({"epoch": epoch, "train_loss": float(hist.history["loss"][0]),
                        "val_macro_f1": float(vf), "val_acc": float(va_acc), "lr": float(lr)})
        log(f"  epoch {epoch:2d}  loss {history[-1]['train_loss']:.4f}  val acc {va_acc:.4f}  "
            f"val macro-F1 {vf:.4f}  lr {lr:.5f}{'  <- best' if improved and not fixed_schedule else ''}")
        if fixed_schedule:
            continue
        if improved:
            best_f1, best_epoch, best_weights, wait = vf, epoch, model.get_weights(), 0
        else:
            wait += 1
            if wait % cfg["lr_patience"] == 0 and lr > cfg["min_lr"]:
                lr = max(lr * 0.5, cfg["min_lr"])
                set_lr(model, lr)
            if wait >= cfg["patience"]:
                log(f"  stopped early at epoch {epoch}")
                break
    if fixed_schedule:
        best_epoch, best_f1 = len(history), history[-1]["val_macro_f1"]
    else:
        model.set_weights(best_weights)
    probs_val = model.predict(x_val, batch_size=1024, verbose=0) if has_val else np.zeros((0, n_classes))
    probs_test = (model.predict(model_inputs(data, te, cfg["use_rr"], rr_set=rs), batch_size=1024, verbose=0)
                  if len(te) else np.zeros((0, n_classes)))
    return {"model": model, "params": int(model.count_params()),
            "history": history, "best_epoch": best_epoch, "epochs_run": len(history),
            "val_macro_f1": best_f1, "seconds": time.time() - start, "class_weights": w,
            "probs_val": probs_val, "probs_test": probs_test}
