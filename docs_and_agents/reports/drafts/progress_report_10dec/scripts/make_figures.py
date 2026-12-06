"""Figures for the 10 Dec 2026 progress report. Every number is read from code/recreated_paper/ files.
Run with the project venv:  ./.venv/Scripts/python docs_and_agents/reports/drafts/progress_report_10dec/scripts/make_figures.py
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
ROOT = HERE.parents[4]
RP = ROOT / "code" / "recreated_paper"
RUNS = {"intra": RP / "results-ahmed" / "20261206-061930_seed42_ep500_kaggle",
        "A": RP / "results-ext" / "20261206-055749_seed42_ep500_inter_kaggle",
        "B": RP / "results-ext" / "20261206-064144_seed42_ep500_inter_rr_kaggle"}
CLS = ["N", "S", "V", "F"]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
PACED = [102, 104, 107, 217]
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def m(run):
    return json.load(open(RUNS[run] / "metrics.json"))["metrics"]["test"]


def box(ax, x, y, w, h, text, fc="#eef4fc", ec=BLUE, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))


# ---- Fig 1: overall workflow -------------------------------------------------------------------------------
def fig_workflow():
    fig, ax = plt.subplots(figsize=(11, 3.6)); ax.set_axis_off(); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6)
    steps = [("MIT-BIH\n48 records\nlead II, 360 Hz", "#f2f2f2", INK2),
             ("Pre-processing\nz-score,\nXQRS R peaks,\n180-sample beats,\nAAMI N/S/V/F", "#eef4fc", BLUE),
             ("Split\nintra: random beats\ninter: DS1 → DS2", "#eef4fc", BLUE),
             ("1D-CNN\n(Ahmed et al. 2023)\nreproduced", "#eef4fc", BLUE),
             ("Extensions\n+ RR features\n+ template / context\n+ augmentation", "#fff1e9", ORANGE),
             ("Evaluation\nper-class P/R/F1,\nmacro F1, AUC,\nconfusion matrix", "#e6f8f4", AQUA)]
    w, h, y = 1.62, 1.9, 0.9
    for i, (t, fc, ec) in enumerate(steps):
        x = 0.1 + i * 1.82
        box(ax, x, y, w, h, t, fc, ec, fs=9.5)
        if i:
            arrow(ax, x - 0.22, y + h / 2, x - 0.01, y + h / 2)
    ax.text(5.5, 0.35, "Blue = reproduction of the base paper    Orange = our extensions    Green = evaluation",
            ha="center", fontsize=9.5, color=INK2)
    save(fig, "fig_workflow.png")


# ---- Fig 2: example beats -----------------------------------------------------------------------------------
def fig_beats():
    d = np.load(RP / "data" / "ahmed2023_beats.npz")
    X, y = d["X"], d["y"]
    t = (np.arange(180) - 90) / 360 * 1000
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
    rng = np.random.default_rng(0)
    names = {"N": "N: normal", "S": "S: supraventricular ectopic", "V": "V: ventricular ectopic", "F": "F: fusion"}
    for c, ax in enumerate(axs):
        idx = rng.choice(np.flatnonzero(y == c), 20, replace=False)
        for i in idx:
            ax.plot(t, X[i], color=BLUE, lw=0.6, alpha=0.35)
        ax.plot(t, np.median(X[y == c], axis=0), color=INK, lw=2, label="class median")
        ax.set_title(names[CLS[c]] + f"  (n = {int((y == c).sum()):,})", fontsize=10)
        ax.set_xlabel("time from R peak (ms)")
    axs[0].set_ylabel("amplitude (z-score)"); axs[0].legend(fontsize=8, loc="lower left", frameon=False)
    fig.tight_layout(); save(fig, "fig_example_beats.png")


# ---- Fig 3: class counts ours vs paper ----------------------------------------------------------------------
def fig_counts():
    ours = np.bincount(np.load(RP / "data" / "ahmed2023_beats.npz")["y"], minlength=4)
    paper = np.array([89694, 2814, 6487, 779])
    x = np.arange(4); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.6))
    b1 = ax.bar(x - w / 2 - 0.01, paper, w, color=INK2, label="Ahmed et al. 2023, Table 1")
    b2 = ax.bar(x + w / 2 + 0.01, ours, w, color=BLUE, label="Our dataset")
    ax.set_yscale("log"); ax.set_ylim(300, 300000); ax.set_xticks(x, CLS); ax.set_ylabel("beats (log scale)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.12, f"{int(b.get_height()):,}", ha="center",
                    fontsize=8.5, color=INK)
    ax.legend(frameon=False, fontsize=9); ax.grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, "fig_class_counts.png")


# ---- Fig 4: CNN architecture --------------------------------------------------------------------------------
def fig_arch():
    fig, ax = plt.subplots(figsize=(11, 3.4)); ax.set_axis_off(); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4)
    items = [("Input\nbeat\n180 × 1", "#f2f2f2", INK2),
             ("Block A\n2× Conv1D 128, k10\nMaxPool 2\nDropout 0.2, BN\n→ 81 × 128", "#eef4fc", BLUE),
             ("Block B\n2× Conv1D 128, k10\nMaxPool 2\nDropout 0.2, BN\n→ 31 × 128", "#eef4fc", BLUE),
             ("Block C\n2× Conv1D 128, k10\nMaxPool 2\nDropout 0.2, BN\n→ 6 × 128", "#eef4fc", BLUE),
             ("Flatten\n768", "#eef4fc", BLUE),
             ("Dense 512\nReLU\nDropout 0.2", "#eef4fc", BLUE),
             ("Dense 4\nsoftmax\nN S V F", "#e6f8f4", AQUA)]
    xs = [0.05, 1.25, 2.95, 4.65, 6.35, 7.65, 9.15]; ws = [1.0, 1.5, 1.5, 1.5, 1.1, 1.3, 1.3]
    for (t, fc, ec), x, w in zip(items, xs, ws):
        box(ax, x, 1.15, w, 1.9, t, fc, ec, fs=9)
    for i in range(len(xs) - 1):
        arrow(ax, xs[i] + ws[i], 2.1, xs[i + 1], 2.1)
    box(ax, 6.35, 0.1, 1.1, 0.75, "RR features\n5 → Dense 16", "#fff1e9", ORANGE, fs=8.5)
    ax.annotate("", (6.9, 1.15), (6.9, 0.85), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2))
    ax.text(7.6, 0.45, "our extension (B): concatenated\nwith the 768 CNN features", fontsize=8.5, color=INK2, va="center")
    ax.text(0.05, 0.45, "Paper model: 1,218,564 parameters.\n+ RR branch: 1,226,852.", fontsize=9, color=INK, va="center")
    save(fig, "fig_architecture.png")


# ---- Fig 5: intra vs inter split ----------------------------------------------------------------------------
def fig_split():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax in axs:
        ax.set_axis_off(); ax.set_xlim(0, 12); ax.set_ylim(0, 5.3)
    recs = sorted(DS1 + DS2 + PACED)
    rng = np.random.default_rng(1)
    for k, r in enumerate(recs):
        cx, cy = 0.5 + (k % 12), 4.3 - (k // 12) * 1.05
        # intra: each record split into train (blue) and test (orange) parts
        axs[0].add_patch(plt.Rectangle((cx - 0.42, cy - 0.38), 0.63, 0.76, color=BLUE))
        axs[0].add_patch(plt.Rectangle((cx + 0.23, cy - 0.38), 0.19, 0.76, color=ORANGE))
        axs[0].text(cx, cy, str(r), ha="center", va="center", fontsize=7.5, color="white")
        col = BLUE if r in DS1 else ORANGE if r in DS2 else "#cccccc"
        axs[1].add_patch(plt.Rectangle((cx - 0.42, cy - 0.38), 0.84, 0.76, color=col))
        axs[1].text(cx, cy, str(r), ha="center", va="center", fontsize=7.5, color="white" if col != "#cccccc" else INK)
    axs[0].set_title("(a) Intra-patient (paper): 75 % / 25 % of every patient's beats", fontsize=10.5)
    axs[1].set_title("(b) Inter-patient (ours): train DS1 patients, test DS2 patients", fontsize=10.5)
    for ax, labs in ((axs[0], [("train + val beats", BLUE), ("test beats", ORANGE)]),
                     (axs[1], [("DS1: train + val (22)", BLUE), ("DS2: test (22)", ORANGE), ("paced, excluded (4)", "#cccccc")])):
        for i, (t, c) in enumerate(labs):
            ax.add_patch(plt.Rectangle((0.1 + i * 4, 0.05), 0.4, 0.35, color=c))
            ax.text(0.6 + i * 4, 0.22, t, va="center", fontsize=9, color=INK)
    save(fig, "fig_split.png")


# ---- Fig 6: RR feature by class -----------------------------------------------------------------------------
def fig_rr():
    rr = np.load(RP / "data" / "ahmed2023_rr.npz")["rr"][:, 0]
    y = np.load(RP / "data" / "ahmed2023_beats.npz")["y"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    data = [rr[y == c] for c in range(4)]
    bp = ax.boxplot(data, showfliers=False, widths=0.5, patch_artist=True, medianprops=dict(color=INK, lw=2))
    for p in bp["boxes"]:
        p.set(facecolor="#eef4fc", edgecolor=BLUE)
    ax.axhline(1.0, color=INK2, lw=1, ls="--")
    for c in range(4):
        med = np.median(data[c]); ax.text(c + 1.3, med, f"median {med:.2f}", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(1, 5), CLS); ax.set_ylabel("pre-RR / patient's mean RR")
    ax.set_title("S and V beats arrive early (ratio < 1); 1.0 = the patient's usual rhythm", fontsize=10.5)
    fig.tight_layout(); save(fig, "fig_rr_by_class.png")


# ---- Fig 7: template-difference idea (P1) -------------------------------------------------------------------
def fig_template():
    d = np.load(RP / "data" / "ahmed2023_beats.npz")
    X, y, rec = d["X"], d["y"], d["record"]
    r = 119                                     # record with many V beats
    msk = rec == r
    tpl = np.median(X[msk], axis=0)
    t = (np.arange(180) - 90) / 360 * 1000
    iN = np.flatnonzero(msk & (y == 0))[100]; iV = np.flatnonzero(msk & (y == 2))[10]
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True)
    axs[0].plot(t, tpl, color=INK, lw=2); axs[0].set_title(f"(a) Template: median beat of record {r}", fontsize=10)
    for ax, i, lab in ((axs[1], iN, "N"), (axs[2], iV, "V")):
        ax.plot(t, X[i], color=BLUE, lw=1.6, label="beat")
        ax.plot(t, X[i] - tpl, color=ORANGE, lw=1.6, label="beat − template")
        ax.set_title(f"({'bc'[ax is axs[2]]}) a {lab} beat and its difference", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    for ax in axs:
        ax.set_xlabel("time from R peak (ms)")
    axs[0].set_ylabel("amplitude (z-score)")
    fig.tight_layout(); save(fig, "fig_template_idea.png")


# ---- Fig 8: per-class F1 across the three runs --------------------------------------------------------------
def fig_f1():
    keys = CLS + ["macro"]
    runs = [("Paper split (intra)", "intra", BLUE), ("A: new patients (inter)", "A", ORANGE),
            ("B: new patients + RR (inter)", "B", AQUA)]
    x = np.arange(len(keys)); w = 0.26
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for k, (lab, run, col) in enumerate(runs):
        v = [m(run)["f1"][c] for c in keys]
        bars = ax.bar(x + (k - 1) * (w + 0.01), v, w, color=col, label=lab)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, ["F1 N", "F1 S", "F1 V", "F1 F", "Macro F1"]); ax.set_ylim(0, 1.1); ax.set_ylabel("test F1")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, "fig_f1_comparison.png")


# ---- Fig 9: paper vs ours ------------------------------------------------------------------------------------
def fig_paper_vs_ours():
    t = m("intra")
    paper = {"P": [1.00, 0.90, 0.98, 0.85], "R": [1.00, 0.93, 0.97, 0.85], "F1": [1.00, 0.92, 0.98, 0.85]}
    ours = {"P": [t["precision"][c] for c in CLS], "R": [t["recall"][c] for c in CLS], "F1": [t["f1"][c] for c in CLS]}
    fig, axs = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for ax, (k, title) in zip(axs, (("P", "Precision"), ("R", "Recall"), ("F1", "F1-score"))):
        x = np.arange(4); w = 0.38
        ax.bar(x - w / 2 - 0.01, paper[k], w, color=INK2, label="Paper (Table 3)")
        ax.bar(x + w / 2 + 0.01, ours[k], w, color=BLUE, label="Ours (seed 42)")
        for i in range(4):
            ax.text(x[i] + w / 2, ours[k][i] + 0.01, f"{ours[k][i]:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x, CLS); ax.set_title(title, fontsize=10.5); ax.set_ylim(0.6, 1.07); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("test score"); axs[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout(); save(fig, "fig_paper_vs_ours.png")


def copy_run_figs():
    for run, tag in (("intra", "intra"), ("A", "inter"), ("B", "inter_rr")):
        shutil.copy(RUNS[run] / "confusion_matrix_test.png", OUT / f"cm_{tag}.png")
        shutil.copy(RUNS[run] / "training_curves.png", OUT / f"curves_{tag}.png")
    print("copied confusion matrices and training curves")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (fig_workflow, fig_beats, fig_counts, fig_arch, fig_split, fig_rr, fig_template, fig_f1, fig_paper_vs_ours,
              copy_run_figs):
        f()
