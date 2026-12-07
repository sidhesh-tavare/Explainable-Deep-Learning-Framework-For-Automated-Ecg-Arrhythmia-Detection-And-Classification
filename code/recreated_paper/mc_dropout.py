"""MC-dropout uncertainty + rejection for a trained run (default: P3, the frozen proposed model). No retraining.

Idea (Gal & Ghahramani 2016; rejection as in Zhang 2024, CSV [33]):
  1. Keep dropout ON at test time and run every DS2 test beat through the model T times (T = 30).
  2. Average the T probability vectors -> MC prediction. Their disagreement -> uncertainty:
       predictive entropy  H = -sum p_mean log p_mean          (total uncertainty)
       mutual information  MI = H - mean_t H(p_t)               (model uncertainty: the passes disagree)
  3. Rank beats by entropy and "refer to a cardiologist" the most uncertain ones. Report macro F1 on the beats the
     model keeps, at coverage levels FIXED IN ADVANCE (100, 95, 90, 80, 70, 60, 50 %). No threshold is tuned on
     the test set; the curve is reported as a whole.
  IMPORTANT for the report: accepted-beat F1 is a different metric from the headline macro F1 (0.690) and must be
  reported separately, together with how many beats (and how many S/F beats) were referred.

Usage:  python mc_dropout.py [--run results/results-proposed/<P3 folder>] [--T 30]
Writes  <run>/mc_dropout/{mc_metrics.json, coverage.csv, coverage.png, mc_test_probs.npz}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P3 = next((HERE / "results" / "results-proposed").glob("*_inter_rr_tpl_ctx_aug_kaggle"), None)
COVERAGES = [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]


def entropy(p, axis=-1):
    return -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=axis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=P3)
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", type=Path, default=HERE / "data" / "ahmed2023_beats.npz")
    ap.add_argument("--rr-data", type=Path, default=HERE / "data" / "ahmed2023_rr.npz")
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N test beats")
    args = ap.parse_args()

    import keras
    from sklearn.metrics import f1_score, precision_recall_fscore_support
    from model import build_model
    from train import CFG, CLASSES, build_inputs

    keras.utils.set_random_seed(args.seed)
    meta = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))
    pr = meta["proposed"]
    d = np.load(args.data)
    X, y, record = d["X"], d["y"], d["record"]
    RR = np.load(args.rr_data)["rr"] if meta["use_rr"] else None
    Xin = build_inputs(X, record, pr["template"], pr["context"])
    te = np.load(args.run / "split_indices.npz")["test"]
    if args.limit:
        te = te[:args.limit]

    mc = CFG["model"]
    kw = dict(n_rr=0 if RR is None else RR.shape[1], n_channels=Xin.shape[-1], augment=pr["augment"])
    trained = keras.models.load_model(args.run / "model.keras", compile=False)
    model = build_model(X.shape[1], len(CLASSES), mc["filters"], mc["kernel"], mc["blocks"], mc["pool"],
                        mc["dropout"], mc["dense"], mc_dropout=True, **kw)
    model.set_weights(trained.get_weights())         # identical layout; only dropout behaves differently
    inp = Xin[te] if RR is None else [Xin[te], RR[te]]

    det = trained.predict(inp, batch_size=1024, verbose=0)          # normal (deterministic) prediction
    probs = np.stack([model.predict(inp, batch_size=1024, verbose=0) for _ in range(args.T)])  # (T, n, 4)
    p_mean = probs.mean(0)
    H = entropy(p_mean)
    MI = H - entropy(probs).mean(0)
    yt = y[te]
    labels = list(range(len(CLASSES)))

    def summary(mask, prob):
        yp = prob[mask].argmax(1)
        p, r, f, _ = precision_recall_fscore_support(yt[mask], yp, labels=labels, zero_division=0)
        return {"macro_f1": float(f1_score(yt[mask], yp, labels=labels, average="macro", zero_division=0)),
                "f1": {c: float(f[i]) for i, c in enumerate(CLASSES)},
                "recall": {c: float(r[i]) for i, c in enumerate(CLASSES)},
                "precision": {c: float(p[i]) for i, c in enumerate(CLASSES)},
                "accuracy": float((yp == yt[mask]).mean())}

    allm = np.ones(len(te), bool)
    order = np.argsort(H)                              # most certain first
    rows = []
    for cov in COVERAGES:
        keep = np.zeros(len(te), bool)
        keep[order[:int(round(cov * len(te)))]] = True
        s = summary(keep, p_mean)
        row = {"coverage": cov, "kept": int(keep.sum()), "referred": int((~keep).sum()),
               "entropy_threshold": float(H[keep].max()), "macro_f1": s["macro_f1"], "accuracy": s["accuracy"]}
        for i, c in enumerate(CLASSES):
            row[f"f1_{c}"] = s["f1"][c]
            row[f"kept_share_{c}"] = float(keep[yt == i].mean())     # share of this class's beats still answered
        rows.append(row)

    correct = p_mean.argmax(1) == yt
    out = args.run / "mc_dropout"
    out.mkdir(exist_ok=True)
    res = {
        "run": args.run.name, "T": args.T, "seed": args.seed, "n_test": int(len(te)),
        "protocol": "inter-patient DS1 -> DS2 (same test set as the headline result)",
        "deterministic": summary(allm, det),
        "mc_mean_no_rejection": summary(allm, p_mean),
        "uncertainty": {"entropy_mean_correct": float(H[correct].mean()), "entropy_mean_wrong": float(H[~correct].mean()),
                        "mi_mean_correct": float(MI[correct].mean()), "mi_mean_wrong": float(MI[~correct].mean()),
                        "entropy_mean_by_class": {c: float(H[yt == i].mean()) for i, c in enumerate(CLASSES)}},
        "coverage_table": rows,
        "note": "Accepted-beat F1 is NOT the headline metric; report it separately with the referred counts.",
    }
    (out / "mc_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "coverage.csv", index=False)
    np.savez_compressed(out / "mc_test_probs.npz", index=te, y_true=yt, p_mean=p_mean, entropy=H, mi=MI, det=det)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(df.coverage * 100, df.macro_f1, "o-", color="#1f4e79", label="macro F1 (accepted beats)")
    for c, col in zip(CLASSES, ["#7f7f7f", "#c55a11", "#2e75b6", "#70ad47"]):
        ax[0].plot(df.coverage * 100, df[f"f1_{c}"], ".--", color=col, label=f"F1 {c}")
    ax[0].invert_xaxis(); ax[0].set_xlabel("coverage = % of test beats the model answers")
    ax[0].set_ylabel("F1"); ax[0].set_title("(a) F1 on accepted beats"); ax[0].legend(fontsize=8)
    for c, col in zip(CLASSES, ["#7f7f7f", "#c55a11", "#2e75b6", "#70ad47"]):
        ax[1].plot(df.coverage * 100, df[f"kept_share_{c}"] * 100, "o-", color=col, label=c)
    ax[1].invert_xaxis(); ax[1].set_xlabel("coverage (%)"); ax[1].set_ylabel("% of the class still answered")
    ax[1].set_title("(b) Which beats get referred"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "coverage.png", dpi=150); plt.close(fig)

    print(json.dumps({k: res[k] for k in ("deterministic", "mc_mean_no_rejection", "uncertainty")}, indent=1))
    print(pd.DataFrame(rows)[["coverage", "referred", "macro_f1"] + [f"f1_{c}" for c in CLASSES]
                             + [f"kept_share_{c}" for c in CLASSES]].round(3).to_string(index=False))
    print("written to", out)


if __name__ == "__main__":
    main()
