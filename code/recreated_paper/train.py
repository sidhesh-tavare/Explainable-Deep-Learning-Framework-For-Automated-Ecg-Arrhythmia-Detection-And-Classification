"""Train and evaluate the Ahmed et al. 2023 1D-CNN exactly as in Algorithm 1 (PDF p.7), section 3.2.2 (p.6), Table 3 (p.10-11).

Pipeline:
  1. load data/ahmed2023_beats.npz
  2. stratified 75/25 train+val / test split (sklearn train_test_split, p.6)
  3. Keras validation_split=0.20 semantics: the LAST 20% of train+val (in split order, no reshuffle) is validation
     -> done explicitly here (same rows Keras would take), so the split is saved and visible
  4. class weights: sklearn 'balanced' on the train+val labels (p.6 "estimating class-weight technique")
  5. Adam(lr 1e-3, legacy decay 1e-6), batch 512, 500 epochs, final weights kept (no early stopping in the paper)
  6. evaluate on test (and on the 74,830-beat train+val set = the paper's "training dataset", F has 584 there, p.11)

Usage:
    python train.py --smoke                       # 2 epochs on 4,000 beats, CPU-friendly
    python train.py [--epochs 500] [--seed 42] [--data PATH] [--results-dir PATH] [--tag kaggle]
    python train.py --split inter [--rr]          # OUR extensions (not in the paper), see below
Env overrides (used on Kaggle): RP_BEATS_NPZ, RP_RR_NPZ, RP_RESULTS_DIR.

Extensions (change ONE thing vs the paper each):
  --split inter : inter-patient (de Chazal): train+val = DS1 records, test = DS2 records (unseen patients).
                  Everything else as in the paper: val = last 20% of the shuffled train+val beats, balanced
                  class weights on train+val, 500 epochs, final weights. Paced records 102/104/107/217 are in
                  neither DS1 nor DS2, so they drop out. The paper's protocol is --split random (default).
  --rr          : adds 5 RR features (data/ahmed2023_rr.npz, add_rr_features.py) through a Dense(16) branch.

PROPOSED model (built on --split inter --rr, one flag added per step; all label-free, see build_inputs):
  --template    : extra channel = beat minus the median beat of the same record ("how does this beat differ from
                  this patient's usual beat?"). Removes the patient's personal beat shape, the reason the paper's
                  model fails on new patients. Uses the record's unlabelled beats only, like the RR mean.
  --context     : 2 extra channels = the previous and the next beat of the same record (falls back to the beat
                  itself at the record's first/last beat).
  --augment     : training-only random amplitude x[0.8,1.2], baseline shift +-0.1 and Gaussian noise SD 0.05.
  --val records : (inter only) validation = 4 WHOLE DS1 records (same deterministic rule as the main pipeline,
                  code/src/ecgxai/data/splits.choose_val_records), training = the other 18 DS1 records.
                  Validation patients are then new patients, like the test set (CLAUDE.md rule 2).
  --select best : keep the weights of the epoch with the best VALIDATION macro F1 (not epoch 500). The test set
                  is never used for this choice.
  --adv LAMBDA  : (inter only) P5: adversarial patient head through a gradient-reversal layer (model.GradientReversal,
                  idea from Jeong 2024, CSV [13]). The head guesses which of the 22 DS1 patients a beat is from; the
                  shared CNN is pushed (strength LAMBDA) to make that impossible -> patient-invariant features.
                  Class weights move into the joint loss (same balanced values). LAMBDA is fixed in advance (0.1).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
CLASSES = CFG["data"]["classes"]
DEFAULT_NPZ = Path(os.environ.get("RP_BEATS_NPZ", HERE / "data" / "ahmed2023_beats.npz"))
DEFAULT_RESULTS = Path(os.environ.get("RP_RESULTS_DIR", HERE / "results"))
DEFAULT_RR = Path(os.environ.get("RP_RR_NPZ", HERE / "data" / "ahmed2023_rr.npz"))
# de Chazal et al. 2004 inter-patient split (same lists as code/src/ecgxai/config.py)
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
       124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
       212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]


def split(y: np.ndarray, seed: int):
    """Indices for train / val / test, as in the paper (p.6)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    trval, test = train_test_split(idx, test_size=CFG["split"]["test_size"], stratify=y, random_state=seed)
    # Keras: split_at = floor(n * (1 - validation_split)); validation = trval[split_at:] (no shuffle)
    split_at = int(np.floor(len(trval) * (1.0 - CFG["split"]["validation_split"])))
    return trval[:split_at], trval[split_at:], test, trval


def inter_split(record: np.ndarray, seed: int):
    """Inter-patient version of split(): DS1 beats (shuffled with the seed, like train_test_split does) form
    train+val, the LAST 20% of them is validation (Keras validation_split rule), DS2 beats are the test set."""
    rng = np.random.RandomState(seed)
    trval = rng.permutation(np.flatnonzero(np.isin(record, DS1)))
    test = np.flatnonzero(np.isin(record, DS2))
    split_at = int(np.floor(len(trval) * (1.0 - CFG["split"]["validation_split"])))
    return trval[:split_at], trval[split_at:], test, trval


def choose_val_records(record: np.ndarray, y: np.ndarray, candidates=DS1, n_val: int = 4,
                       target: float = 0.2) -> list[int]:
    """Copy of code/src/ecgxai/data/splits.choose_val_records: the n_val DS1 records whose class shares are
    closest to `target`, exhaustive over C(22,4) = 7,315 combinations (deterministic, no seed)."""
    from itertools import combinations
    cand = np.array(sorted(candidates))
    per_rec = np.stack([np.bincount(y[record == r], minlength=len(CLASSES)) for r in cand])
    total = per_rec.sum(axis=0)
    best, best_cost = None, np.inf
    for combo in combinations(range(len(cand)), n_val):
        vc = per_rec[list(combo)].sum(axis=0)
        if np.any(vc == 0) or np.any(total - vc == 0):
            continue
        cost = np.abs(vc / np.maximum(total, 1) - target).sum()
        if cost < best_cost:
            best, best_cost = combo, cost
    return [int(r) for r in cand[list(best)]]


def inter_split_records(record: np.ndarray, y: np.ndarray, seed: int):
    """Inter-patient split with record-wise validation: val = 4 whole DS1 records, train = the other DS1 records."""
    val_recs = choose_val_records(record, y)
    rng = np.random.RandomState(seed)
    trval = rng.permutation(np.flatnonzero(np.isin(record, DS1)))
    va_mask = np.isin(record[trval], val_recs)
    test = np.flatnonzero(np.isin(record, DS2))
    return trval[~va_mask], trval[va_mask], test, trval, val_recs


def build_inputs(X: np.ndarray, record: np.ndarray, template: bool, context: bool) -> np.ndarray:
    """(n, 180, C) float32 input. Channel 0 is always the paper's beat. The dataset is sorted by record then
    R-peak (checked in the tests), so the previous/next row of the same record is the neighbouring beat."""
    chans = [X]
    if template:
        tpl = np.empty_like(X)
        for r in np.unique(record):
            m = record == r
            tpl[m] = np.median(X[m], axis=0)        # this patient's typical beat (mostly N in nearly all records)
        chans.append(X - tpl)
    if context:
        same_prev = np.r_[False, record[1:] == record[:-1]]
        same_next = np.r_[record[:-1] == record[1:], False]
        prev = np.where(same_prev[:, None], np.roll(X, 1, axis=0), X)
        nxt = np.where(same_next[:, None], np.roll(X, -1, axis=0), X)
        chans += [prev, nxt]
    return np.stack(chans, axis=-1).astype(np.float32)


def balanced_weights(y: np.ndarray) -> dict:
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.arange(len(CLASSES))
    w = compute_class_weight("balanced", classes=classes, y=y)
    return {int(c): float(v) for c, v in zip(classes, w)}


def metrics(y_true, prob, loss=None) -> dict:
    from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                                 roc_auc_score)
    y_pred = prob.argmax(1)
    labels = list(range(len(CLASSES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {"n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)), "loss": loss,
           "precision": {}, "recall": {}, "f1": {}, "auc": {}, "support": {}}
    for i, c in enumerate(CLASSES):
        out["precision"][c], out["recall"][c], out["f1"][c] = float(p[i]), float(r[i]), float(f[i])
        out["support"][c] = int(s[i])
        try:
            out["auc"][c] = float(roc_auc_score((y_true == i).astype(int), prob[:, i]))
        except ValueError:          # a class absent from a tiny smoke subset
            out["auc"][c] = float("nan")
    for k in ("precision", "recall", "f1", "auc"):   # paper "Average" = unweighted mean over classes (p.10)
        out[k]["macro"] = float(np.nanmean([out[k][c] for c in CLASSES]))
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out


def compare(ours: dict, paper: dict) -> list[dict]:
    rows = [{"metric": "accuracy", "class": "", "paper": paper["accuracy"], "ours": round(ours["accuracy"], 4)},
            {"metric": "loss", "class": "", "paper": paper["loss"],
             "ours": None if ours["loss"] is None else round(ours["loss"], 4)}]
    for m in ("precision", "recall", "f1", "auc"):
        for c in CLASSES + ["macro"]:
            rows.append({"metric": m, "class": c, "paper": paper[m][c], "ours": round(ours[m][c], 4)})
    for r in rows:
        r["diff"] = None if r["ours"] is None else round(r["ours"] - r["paper"], 4)
        r["matches_at_2dp"] = None if r["ours"] is None else bool(round(r["ours"], 2) == r["paper"])
    return rows


def plot_history(hist: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, k in zip(ax, ("accuracy", "loss")):
        a.plot(hist["epoch"] + 1, hist[k], label="train")
        a.plot(hist["epoch"] + 1, hist[f"val_{k}"], label="validation")
        a.set_xlabel("epoch"); a.set_ylabel(k); a.set_title(f"({'ab'[k == 'loss']}) {k.title()} curve"); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_cm(cm, title: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.1f}%", ha="center", va="center",
                    color="white" if pct[i, j] > 60 else "black", fontsize=9)
    ax.set_xticks(range(len(CLASSES)), CLASSES); ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny stratified subset, few epochs")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=CFG["split"]["seed"])
    ap.add_argument("--data", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--tag", default="", help="free text added to the run id, e.g. kaggle")
    ap.add_argument("--verbose", type=int, default=2)
    ap.add_argument("--split", choices=["random", "inter"], default="random",
                    help="random = the paper (intra-patient); inter = train DS1 -> test DS2 (our extension)")
    ap.add_argument("--rr", action="store_true", help="add the 5 RR features (our extension)")
    ap.add_argument("--rr-data", type=Path, default=DEFAULT_RR)
    ap.add_argument("--template", action="store_true", help="proposed: + beat minus record median beat channel")
    ap.add_argument("--context", action="store_true", help="proposed: + previous and next beat channels")
    ap.add_argument("--augment", action="store_true", help="proposed: training-only amplitude/baseline/noise")
    ap.add_argument("--val", choices=["beats", "records"], default="beats",
                    help="beats = last 20%% of shuffled train+val beats (paper); records = 4 whole DS1 records (inter only)")
    ap.add_argument("--select", choices=["last", "best"], default="last",
                    help="last = weights after the final epoch (paper); best = epoch with best validation macro F1")
    ap.add_argument("--adv", type=float, default=0.0,
                    help="P5: adversarial patient head with gradient-reversal strength LAMBDA (0 = off)")
    args = ap.parse_args()
    if args.adv and args.split != "inter":
        ap.error("--adv needs --split inter (patients = DS1 records)")

    import keras
    import tensorflow as tf
    from model import build_model, compile_model

    keras.utils.set_random_seed(args.seed)
    d = np.load(args.data)
    X, y, record = d["X"], d["y"], d["record"]
    RR = np.load(args.rr_data)["rr"] if args.rr else None
    Xin = build_inputs(X, record, args.template, args.context)   # (n, 180, C); C = 1 for the paper
    if args.smoke:                                   # stratified subset so every class is present
        from sklearn.model_selection import train_test_split
        keep, _ = train_test_split(np.arange(len(y)), train_size=CFG["smoke"]["n_beats"], stratify=y,
                                   random_state=args.seed)
        keep = np.sort(keep)
        X, y, record, Xin = X[keep], y[keep], record[keep], Xin[keep]
        RR = None if RR is None else RR[keep]
    epochs = args.epochs or (CFG["smoke"]["epochs"] if args.smoke else CFG["train"]["epochs"])

    val_recs = []
    if args.split == "random":
        tr, va, te, trval = split(y, args.seed)
    elif args.val == "records":
        tr, va, te, trval, val_recs = inter_split_records(record, y, args.seed)
        print("validation records (whole patients):", val_recs)
    else:
        tr, va, te, trval = inter_split(record, args.seed)
    cw = balanced_weights(y[trval])
    print(f"beats {len(y)} | train {len(tr)} val {len(va)} test {len(te)} | class weights {cw}")

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_seed{args.seed}_ep{epochs}"
    run_id += ("_inter" if args.split == "inter" else "") + ("_rr" if args.rr else "")
    run_id += ("_tpl" if args.template else "") + ("_ctx" if args.context else "") + ("_aug" if args.augment else "")
    run_id += ("_valrec" if args.val == "records" else "") + ("_best" if args.select == "best" else "")
    run_id += (f"_adv{args.adv:g}" if args.adv else "")
    run_id += ("_" + args.tag if args.tag else "") + ("_smoke" if args.smoke else "")
    out = args.results_dir / run_id
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "split_indices.npz", train=tr, val=va, test=te)

    n_cls = len(CLASSES)
    pat_recs = sorted(int(r) for r in np.unique(record[trval]))      # adversarial head: one output per DS1 patient
    pat_id = np.zeros(len(y), dtype=np.float32)
    for i, r in enumerate(pat_recs):
        pat_id[record == r] = i                       # DS2 beats keep 0; the patient head is never used for them
    mc = CFG["model"]
    model = compile_model(build_model(X.shape[1], n_cls, mc["filters"], mc["kernel"], mc["blocks"],
                                      mc["pool"], mc["dropout"], mc["dense"],
                                      n_rr=0 if RR is None else RR.shape[1], n_channels=Xin.shape[-1],
                                      augment=args.augment, n_patients=len(pat_recs) if args.adv else 0,
                                      adv_lambda=args.adv),
                          CFG["train"]["lr"], CFG["train"]["decay"], n_classes=n_cls if args.adv else 0)

    def inp(idx):                                    # one input (paper) or [beat, rr] (extension)
        return Xin[idx] if RR is None else [Xin[idx], RR[idx]]

    def target(idx):                                 # adversarial model: y = [class, patient, class weight]
        if not args.adv:
            return y[idx]
        w = np.array([cw[int(c)] for c in y[idx]], dtype=np.float32)
        return np.stack([y[idx].astype(np.float32), pat_id[idx], w], axis=1)

    def predict(idx):                                # class probabilities only
        return model.predict(inp(idx), batch_size=CFG["train"]["batch_size"], verbose=0)[:, :n_cls]

    class BestValF1(keras.callbacks.Callback):
        """Validation macro F1 every epoch (logged to history.csv); remembers the best epoch's weights."""
        def __init__(self):
            super().__init__()
            self.best, self.best_epoch, self.weights = -1.0, 0, None

        def on_epoch_end(self, epoch, logs=None):
            from sklearn.metrics import f1_score
            p = predict(va).argmax(1)
            f = float(f1_score(y[va], p, average="macro", labels=list(range(len(CLASSES))), zero_division=0))
            logs["val_macro_f1"] = f
            if f > self.best:
                self.best, self.best_epoch, self.weights = f, epoch + 1, self.model.get_weights()

    sel = BestValF1()
    cbs = ([sel] if args.select == "best" else []) + [keras.callbacks.CSVLogger(str(out / "history.csv"))]
    t0 = time.time()
    model.fit(inp(tr), target(tr), validation_data=(inp(va), target(va)), batch_size=CFG["train"]["batch_size"],
              epochs=epochs, class_weight=None if args.adv else cw, shuffle=True, verbose=args.verbose,
              callbacks=cbs)
    train_sec = time.time() - t0
    if args.select == "best":                        # chosen on VALIDATION macro F1 only
        model.set_weights(sel.weights)
        print(f"selected epoch {sel.best_epoch} (val macro F1 {sel.best:.4f})")
    model.save(out / "model.keras")                  # paper: final weights; --select best: best-val epoch

    bs = CFG["train"]["batch_size"]
    res = {}
    for name, idx in (("test", te), ("train", trval), ("train_fit_only", tr), ("val", va)):
        prob = predict(idx)
        if args.adv:                                  # unweighted class cross-entropy, same as evaluate() otherwise
            loss = float(-np.mean(np.log(np.clip(prob[np.arange(len(idx)), y[idx]], 1e-7, 1.0))))
        else:
            loss = float(model.evaluate(inp(idx), y[idx], batch_size=bs, verbose=0)[0])
        res[name] = metrics(y[idx], prob, loss)
        if name == "test":
            np.savez_compressed(out / "test_predictions.npz", y_true=y[idx], prob=prob, index=idx)

    hist = pd.read_csv(out / "history.csv")
    plot_history(hist, out / "training_curves.png")
    plot_cm(res["test"]["confusion_matrix"], "Testing confusion matrix", out / "confusion_matrix_test.png")
    plot_cm(res["train"]["confusion_matrix"], "Training (train+val) confusion matrix", out / "confusion_matrix_train.png")

    pt = CFG["paper_targets"]
    report = {
        "run_id": run_id, "smoke": args.smoke, "seed": args.seed, "epochs": epochs,
        "split": args.split, "use_rr": bool(args.rr),
        "validation": {"mode": args.val if args.split == "inter" else "beats", "records": val_recs,
                       "select": args.select, "best_epoch": sel.best_epoch if args.select == "best" else epochs,
                       "best_val_macro_f1": sel.best if args.select == "best" else None},
        "proposed": {"template": bool(args.template), "context": bool(args.context), "augment": bool(args.augment),
                     "input_channels": int(Xin.shape[-1]), "adversarial_lambda": args.adv,
                     "adversarial_patients": pat_recs if args.adv else []},
        "protocol": "intra-patient (paper: random beat split)" if args.split == "random"
                    else "inter-patient (train DS1 -> test DS2, unseen patients; our extension)",
        "test_records": sorted(int(r) for r in np.unique(record[te])),
        "n_beats": int(len(y)), "split_sizes": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)),
                                                "train_val": int(len(trval))},
        "paper_split_sizes": pt["split_sizes"], "class_weights": cw,
        "train_seconds": round(train_sec, 1), "seconds_per_epoch": round(train_sec / epochs, 2),
        "env": {"tensorflow": tf.__version__, "keras": keras.__version__, "python": platform.python_version(),
                "gpus": [g.name for g in tf.config.list_physical_devices("GPU")]},
        "params": int(model.count_params()),
        "metrics": res,
        "comparison_vs_paper": {"test": compare(res["test"], pt["test"]),
                                "train": compare(res["train"], pt["train"])},
        "notes": "'train' = 74,830-beat train+val set (the paper's 'training dataset': F=584 there, p.11). "
                 "Losses are unweighted model.evaluate losses.",
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump(CFG, sort_keys=False), encoding="utf-8")
    cmp = pd.DataFrame(report["comparison_vs_paper"]["test"])
    cmp.to_csv(out / "comparison_test.csv", index=False)
    print(f"\nrun {run_id}: {train_sec:.0f} s training ({train_sec / epochs:.1f} s/epoch)")
    print(f"[{report['protocol']}] TEST vs paper Table 3 (the paper is intra-patient):\n" + cmp.to_string(index=False))
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
