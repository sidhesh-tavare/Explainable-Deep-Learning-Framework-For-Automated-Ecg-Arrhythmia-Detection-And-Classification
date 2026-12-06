"""Figures that show, step by step, how a raw MIT-BIH record becomes the beats in mitdb_beats.npz.

Used by notebooks/V3_preprocessing_demo/preprocessing_demo.ipynb and scripts/make_preprocessing_pdf.py.
Every figure calls the SAME functions as the pipeline (bandpass, rr_features, zscore), so what
is shown is exactly what the model gets.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, freqz

from .. import config
from ..data.preprocess import bandpass, load_dataset, rr_features, zscore

COLORS = {"N": "#4C72B0", "S": "#DD8452", "V": "#C44E52", "F": "#8172B3"}
REGION_COLORS = {"P": "#55A868", "QRS": "#C44E52", "T": "#4C72B0"}


def read_record(record: int, raw_dir: Path = config.RAW_DIR):
    """Raw MLII signal (mV), filtered signal, annotation samples and symbols."""
    import wfdb

    path = str(Path(raw_dir) / str(record))
    rec = wfdb.rdrecord(path)
    raw = rec.p_signal[:, rec.sig_name.index(config.LEAD)]
    ann = wfdb.rdann(path, "atr")
    return raw, bandpass(raw, fs=rec.fs), np.asarray(ann.sample), np.array(ann.symbol)


def _aami(sym):
    return config.AAMI_MAP.get(sym)


# ---------------------------------------------------------------------------------------------
def fig_pipeline_overview():
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.axis("off")
    steps = [
        ("1  Raw record", "PhysioNet MIT-BIH: .dat (signal), .hea (header), .atr (expert beat labels)\n"
                          "44 records used; paced 102, 104, 107, 217 excluded. Lead MLII, 360 Hz"),
        ("2  Band-pass filter", "Butterworth order 2, 0.5-40 Hz, filtfilt (zero phase)\n"
                                "removes baseline wander (<0.5 Hz) and muscle / mains noise (>40 Hz)"),
        ("3  Find beats", "Use the annotated R-peak positions and beat symbols from the .atr file"),
        ("4  RR features", "pre-RR, post-RR, local RR (mean of last 10), each / the record's mean RR"),
        ("5  Cut window", "90 samples before + 162 after the R peak = 252 samples = -250 ... +450 ms"),
        ("6  z-score", "(x - mean) / std for each beat: shape kept, amplitude differences removed"),
        ("7  AAMI label", "N = {N, L, R, e, j}   S = {A, a, J, S}   V = {V, E}   F = {F};  Q and others dropped"),
        ("8  Save", "data/processed/mitdb_beats.npz: X (n, 252), rr (n, 3), y, record, sample"),
    ]
    for i, (title, text) in enumerate(steps):
        y = 0.94 - i * 0.12
        ax.add_patch(plt.Rectangle((0.0, y - 0.045), 0.22, 0.09, color="#4C72B0", alpha=0.9,
                                   transform=ax.transAxes))
        ax.text(0.11, y, title, ha="center", va="center", color="white", fontsize=10.5,
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.24, y, text, ha="left", va="center", fontsize=9.5, transform=ax.transAxes)
        if i < len(steps) - 1:
            ax.annotate("", xy=(0.11, y - 0.075), xytext=(0.11, y - 0.045), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_title("From raw MIT-BIH record to model input (src/ecgxai/data/preprocess.py)", fontsize=12)
    fig.tight_layout()
    return fig


def fig_filter_response():
    nyq = config.FS / 2
    b, a = butter(config.FILTER_ORDER, [config.BANDPASS[0] / nyq, config.BANDPASS[1] / nyq], btype="band")
    w, h = freqz(b, a, worN=8192, fs=config.FS)
    gain = np.abs(h) ** 2                    # filtfilt applies the filter twice -> |H|^2
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.semilogx(w[1:], 20 * np.log10(np.maximum(gain[1:], 1e-12)), color="black")
    for f, lab in ((config.BANDPASS[0], "0.5 Hz"), (config.BANDPASS[1], "40 Hz")):
        ax.axvline(f, color="tab:red", ls="--", lw=1)
        ax.text(f * 1.05, -55, lab, color="tab:red")
    ax.axvspan(0.05, 0.5, color="tab:green", alpha=0.08)
    ax.text(0.07, 3, "baseline wander\n(breathing, movement)", fontsize=8)
    ax.axvspan(40, 180, color="tab:orange", alpha=0.08)
    ax.text(48, 3, "muscle noise,\n50/60 Hz mains", fontsize=8)
    ax.text(2.2, 3, "QRS / P / T energy", fontsize=8)
    ax.set_xlim(0.05, 180)
    ax.set_ylim(-60, 12)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (dB)")
    ax.set_title("Effective frequency response of the zero-phase band-pass filter (filtfilt)")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def fig_raw_vs_filtered(record=208, start_s=60.0, dur_s=10.0, raw_dir=config.RAW_DIR):
    raw, filt, samples, symbols = read_record(record, raw_dir)
    a, b = int(start_s * config.FS), int((start_s + dur_s) * config.FS)
    t = np.arange(a, b) / config.FS
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    axes[0].plot(t, raw[a:b], color="gray", lw=0.9)
    axes[0].set_title(f"Record {record}, lead MLII: RAW signal (baseline offset and slow drift, small high-frequency noise)")
    axes[1].plot(t, filt[a:b], color="black", lw=0.9)
    axes[1].set_title("After band-pass 0.5-40 Hz (filtfilt): baseline flat, R peaks not shifted")
    m = (samples >= a) & (samples < b)
    for s, sym in zip(samples[m], symbols[m]):
        c = _aami(sym)
        if c is None:
            continue
        for ax, sig in ((axes[0], raw), (axes[1], filt)):
            ax.plot(s / config.FS, sig[s], "o", ms=5, color=COLORS[c])
        axes[1].text(s / config.FS, filt[s] + 0.15, f"{sym}->{c}", ha="center", fontsize=8, color=COLORS[c])
    for ax in axes:
        ax.set_ylabel("mV")
        ax.grid(alpha=0.3)
    axes[1].set_xlabel("Time (s)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[c], label=c) for c in config.CLASSES]
    axes[0].legend(handles=handles, title="AAMI class of annotation", fontsize=8, ncol=4, loc="upper right")
    fig.tight_layout()
    return fig


def fig_window_regions(record=208, raw_dir=config.RAW_DIR):
    """One N beat: the 252-sample window, R peak at index 90, and the P / QRS / T windows (ms)."""
    _, filt, samples, symbols = read_record(record, raw_dir)
    k = [i for i in range(1, len(samples) - 1) if symbols[i] == "N" and samples[i] > 30 * config.FS][0]
    r = samples[k]
    seg = filt[r - config.WIN_BEFORE - 60: r + config.WIN_AFTER + 60]
    t_ms = (np.arange(len(seg)) - config.WIN_BEFORE - 60) / config.FS * 1000
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    ax.plot(t_ms, seg, color="black", lw=1.2)
    ax.axvspan(-config.WIN_BEFORE / config.FS * 1000, config.WIN_AFTER / config.FS * 1000,
               color="gold", alpha=0.15, label="252-sample window kept")
    for name, (lo, hi) in config.REGIONS_MS.items():
        ax.axvspan(lo, hi, ymin=0.02, ymax=0.10, color=REGION_COLORS[name], alpha=0.85)
        ax.text((lo + hi) / 2, 0.06, f"{name}  [{lo}, {hi}] ms" if name != "QRS" else "QRS", ha="center",
                va="center", fontsize=7.5, color="white", fontweight="bold", transform=ax.get_xaxis_transform())
    ax.axvline(0, color="tab:red", ls="--", lw=1, label="annotated R peak")
    ax.set_xlabel("Time relative to R peak (ms)")
    ax.set_ylabel("Filtered amplitude (mV)")
    ax.set_title(f"Cutting the window (record {record}, sample {r})")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    win = filt[r - config.WIN_BEFORE: r + config.WIN_AFTER]
    z = zscore(win)
    ax = axes[1]
    ax.plot(np.arange(config.WIN_LEN), z, color="black")
    ax.axvline(config.WIN_BEFORE, color="tab:red", ls="--", lw=1)
    ax.text(config.WIN_BEFORE + 3, z.max() * 0.9, "index 90 = R peak", color="tab:red", fontsize=8)
    ax.set_xlabel("Sample index in the beat (0-251)")
    ax.set_ylabel("z-score")
    ax.set_title(f"After z-score: model input\n(mean {win.mean():.2f} mV and std {win.std():.2f} mV removed)",
                 fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_rr_explained(record=209, center_sample=173984, n_beats=7, raw_dir=config.RAW_DIR):
    """A strip around a real S beat with every RR interval written on it."""
    _, filt, samples, symbols = read_record(record, raw_dir)
    beat_mask = np.isin(symbols, list(config.BEAT_SYMBOLS))
    r_peaks, syms = samples[beat_mask], symbols[beat_mask]
    k = int(np.argmin(np.abs(r_peaks - center_sample)))
    lo, hi = max(k - n_beats // 2, 1), min(k + n_beats // 2, len(r_peaks) - 2)
    a, b = r_peaks[lo] - 120, r_peaks[hi] + 120
    t = np.arange(a, b) / config.FS
    mean_rr = np.diff(r_peaks).mean() / config.FS
    idx, rr_sec = rr_features(r_peaks)
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(t, filt[a:b], color="black", lw=1)
    top = filt[a:b].max()
    for j in range(lo, hi + 1):
        c = _aami(syms[j]) or "N"
        ax.plot(r_peaks[j] / config.FS, filt[r_peaks[j]], "o", color=COLORS[c], ms=7)
        ax.text(r_peaks[j] / config.FS, top + 0.35, f"{syms[j]} ({c})", ha="center", color=COLORS[c],
                fontsize=9, fontweight="bold")
        if j < hi:
            rr = (r_peaks[j + 1] - r_peaks[j]) / config.FS
            mid = (r_peaks[j] + r_peaks[j + 1]) / 2 / config.FS
            ax.annotate("", xy=(r_peaks[j + 1] / config.FS, top + 0.15), xytext=(r_peaks[j] / config.FS, top + 0.15),
                        arrowprops=dict(arrowstyle="<->", color="gray"))
            ax.text(mid, top + 0.2, f"{rr:.3f} s\n({rr / mean_rr:.2f}x)", ha="center", va="bottom", fontsize=8)
    jj = int(np.where(idx == k)[0][0])
    ax.set_ylim(filt[a:b].min() - 0.2, top + 0.9)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("mV")
    ax.set_title(f"RR intervals, record {record} (record mean RR = {mean_rr:.3f} s). Centre beat '{syms[k]}': "
                 f"pre-RR {rr_sec[jj, 0]:.3f} s = {rr_sec[jj, 0] / mean_rr:.2f}x, "
                 f"post-RR {rr_sec[jj, 1]:.3f} s = {rr_sec[jj, 1] / mean_rr:.2f}x", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_class_examples(data=None, n_overlay=200, seed=0):
    """Top row: one typical beat per class. Bottom row: mean +- sd of n_overlay random beats per class."""
    data = data if data is not None else load_dataset()
    rng = np.random.RandomState(seed)
    t_ms = (np.arange(config.WIN_LEN) - config.WIN_BEFORE) / config.FS * 1000
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True, sharey="row")
    for k, c in enumerate(config.CLASSES):
        idx = np.where(data["y"] == k)[0]
        mean_beat = data["X"][idx].mean(axis=0)
        typical = idx[np.argmin(((data["X"][idx] - mean_beat) ** 2).sum(axis=1))]
        axes[0, k].plot(t_ms, data["X"][typical], color=COLORS[c], lw=1.5)
        axes[0, k].set_title(f"{c}: typical beat (record {data['record'][typical]})\n"
                             f"pre-RR {data['rr'][typical, 0]:.2f}x, post-RR {data['rr'][typical, 1]:.2f}x", fontsize=9)
        pick = rng.choice(idx, size=min(n_overlay, len(idx)), replace=False)
        m, s = data["X"][pick].mean(axis=0), data["X"][pick].std(axis=0)
        axes[1, k].plot(t_ms, m, color=COLORS[c], lw=1.5)
        axes[1, k].fill_between(t_ms, m - s, m + s, color=COLORS[c], alpha=0.25)
        axes[1, k].set_title(f"{c}: mean +- sd of {len(pick)} beats (n total = {len(idx):,})", fontsize=9)
        axes[1, k].set_xlabel("ms from R peak")
        for r in range(2):
            axes[r, k].axvline(0, color="gray", ls=":", lw=0.8)
            axes[r, k].grid(alpha=0.3)
    axes[0, 0].set_ylabel("z-score")
    axes[1, 0].set_ylabel("z-score")
    fig.suptitle("What the model sees: z-scored 252-sample beats per AAMI class", fontsize=12)
    fig.tight_layout()
    return fig


def fig_rr_distributions(data=None):
    data = data if data is not None else load_dataset()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for j, name in enumerate(("pre-RR / mean RR", "post-RR / mean RR", "local RR / mean RR")):
        vals = [data["rr"][data["y"] == k, j] for k in range(4)]
        bp = axes[j].boxplot(vals, tick_labels=config.CLASSES, showfliers=False, patch_artist=True)
        for patch, c in zip(bp["boxes"], config.CLASSES):
            patch.set_facecolor(COLORS[c])
            patch.set_alpha(0.6)
        for k, v in enumerate(vals):
            axes[j].text(k + 1, np.percentile(v, 75) + 0.03, f"{np.median(v):.2f}", ha="center", fontsize=8)
        axes[j].axhline(1.0, color="gray", ls="--", lw=0.8)
        axes[j].set_title(name)
        axes[j].grid(alpha=0.3)
    axes[0].set_ylabel("Ratio to the patient's mean RR (1 = on time)")
    fig.suptitle("RR features per class (median written above each box): S and V beats come EARLY; "
                 "V beats are followed by a long pause", fontsize=11)
    fig.tight_layout()
    return fig


def fig_class_counts(data=None):
    from ..data.preprocess import class_count_table

    data = data if data is not None else load_dataset()
    table = class_count_table(data)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(4)
    for i, (name, col) in enumerate((("DS1", "#4C72B0"), ("DS2", "#DD8452"))):
        vals = table.loc[name, config.CLASSES].values
        bars = axes[0].bar(x + (i - 0.5) * 0.38, vals, 0.38, label=f"{name} ({int(vals.sum()):,} beats)", color=col)
        axes[0].bar_label(bars, labels=[f"{v:,}" for v in vals], fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, config.CLASSES)
    axes[0].set_ylabel("Beats (log scale)")
    axes[0].set_title("Class counts per inter-patient set")
    axes[0].legend(fontsize=8)
    axes[1].axis("off")
    cell = [[name] + [f"{int(v):,}" for v in table.loc[name].values] for name in table.index]
    tb = axes[1].table(cellText=cell, colLabels=["Set"] + list(table.columns), loc="center", cellLoc="center")
    tb.scale(1, 1.8)
    axes[1].set_title("data/processed/class_counts.csv")
    fig.tight_layout()
    return fig


ALL_FIGURES = [
    ("Pipeline overview", fig_pipeline_overview),
    ("Filter frequency response", fig_filter_response),
    ("Raw vs filtered", fig_raw_vs_filtered),
    ("Window and P/QRS/T regions", fig_window_regions),
    ("RR intervals explained", fig_rr_explained),
    ("Beats per class", fig_class_examples),
    ("RR feature distributions", fig_rr_distributions),
    ("Class counts", fig_class_counts),
]
