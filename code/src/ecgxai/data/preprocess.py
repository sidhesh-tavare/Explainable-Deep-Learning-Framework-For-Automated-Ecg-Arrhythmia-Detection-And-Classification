"""Objective 1: preprocessing of the raw MIT-BIH records.

Pipeline per record:
    read lead MLII -> band-pass 0.5-40 Hz (zero phase) -> for every annotated beat:
    cut 252 samples around the R peak -> z-score -> RR features -> AAMI label.

Output contract (see docs/PIPELINE.md):
    X       float32 (n, 252)   z-scored beat windows
    rr      float32 (n, 3)     [pre-RR, post-RR, local-RR], each divided by the record's mean RR
    rr_sec  float32 (n, 3)     the same three intervals in seconds (for plots / explanations)
    y       int8    (n,)       0=N, 1=S, 2=V, 3=F
    record  int16   (n,)       MIT-BIH record number (needed for patient-wise splits)
    sample  int32   (n,)       R-peak sample index inside the record
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from .. import config


def bandpass(signal: np.ndarray, fs: int = config.FS, band=config.BANDPASS,
             order: int = config.FILTER_ORDER) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter (filtfilt => no shift of the R peak)."""
    nyq = fs / 2.0
    b, a = butter(order, [band[0] / nyq, band[1] / nyq], btype="band")
    return filtfilt(b, a, signal)


def zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-beat z-score along the last axis."""
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    return (x - mu) / (sd + eps)


def rr_features(r_peaks: np.ndarray, fs: int = config.FS,
                local_beats: int = config.LOCAL_RR_BEATS):
    """RR features for every beat except the first and last.

    Returns (idx, rr_sec) where idx indexes into r_peaks and rr_sec is (len(idx), 3):
    pre-RR, post-RR and local-RR (mean of the last `local_beats` pre-RRs, current one included).
    """
    rr = np.diff(r_peaks) / fs                    # rr[i] = interval between beat i and i+1
    idx = np.arange(1, len(r_peaks) - 1)          # beats that have both neighbours
    pre = rr[idx - 1]
    post = rr[idx]
    csum = np.concatenate([[0.0], np.cumsum(rr)])
    lo = np.maximum(idx - local_beats, 0)
    local = (csum[idx] - csum[lo]) / (idx - lo)
    return idx, np.stack([pre, post, local], axis=1)


def process_record(record: int, raw_dir: Path = config.RAW_DIR) -> dict:
    """Extract all labelled N/S/V/F beats from one record."""
    import wfdb

    path = str(Path(raw_dir) / str(record))
    rec = wfdb.rdrecord(path)
    if config.LEAD not in rec.sig_name:
        raise ValueError(f"Record {record} has no {config.LEAD} lead (leads: {rec.sig_name})")
    sig = rec.p_signal[:, rec.sig_name.index(config.LEAD)].astype(np.float64)
    sig = bandpass(sig, fs=rec.fs)

    ann = wfdb.rdann(path, "atr")
    symbols = np.array(ann.symbol)
    samples = np.asarray(ann.sample)
    is_beat = np.isin(symbols, list(config.BEAT_SYMBOLS))
    r_peaks, beat_syms = samples[is_beat], symbols[is_beat]

    idx, rr_sec = rr_features(r_peaks, fs=rec.fs)
    mean_rr = np.diff(r_peaks).mean() / rec.fs

    X, RR, RRs, Y, S = [], [], [], [], []
    for j, k in enumerate(idx):
        label = config.AAMI_MAP.get(beat_syms[k])
        if label is None:                       # Q, paced, unclassifiable -> dropped
            continue
        start, stop = r_peaks[k] - config.WIN_BEFORE, r_peaks[k] + config.WIN_AFTER
        if start < 0 or stop > len(sig):        # window crosses the record edge
            continue
        X.append(sig[start:stop])
        RRs.append(rr_sec[j])
        RR.append(rr_sec[j] / mean_rr)
        Y.append(config.CLASSES.index(label))
        S.append(r_peaks[k])

    n = len(Y)
    return {
        "X": zscore(np.asarray(X, dtype=np.float64)).astype(np.float32).reshape(n, config.WIN_LEN),
        "rr": np.asarray(RR, dtype=np.float32).reshape(n, 3),
        "rr_sec": np.asarray(RRs, dtype=np.float32).reshape(n, 3),
        "y": np.asarray(Y, dtype=np.int8),
        "record": np.full(n, record, dtype=np.int16),
        "sample": np.asarray(S, dtype=np.int32),
    }


def build_dataset(records=config.ALL_RECORDS, raw_dir: Path = config.RAW_DIR,
                  verbose: bool = True) -> dict:
    parts = []
    for r in records:
        if r in config.PACED_RECORDS:
            raise ValueError(f"Paced record {r} must not be used")
        d = process_record(r, raw_dir)
        if verbose:
            counts = np.bincount(d["y"], minlength=len(config.CLASSES))
            print(f"  record {r}: {len(d['y']):5d} beats  " +
                  "  ".join(f"{c}={n}" for c, n in zip(config.CLASSES, counts)))
        parts.append(d)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def save_dataset(data: dict, path: Path = config.BEATS_NPZ) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data, classes=np.array(config.CLASSES),
                        fs=config.FS, win_before=config.WIN_BEFORE, win_after=config.WIN_AFTER)
    return path


def load_dataset(path: Path = config.BEATS_NPZ) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in ("X", "rr", "rr_sec", "y", "record", "sample")}


def class_count_table(data: dict):
    """Class counts for DS1, DS2 and all records (pandas DataFrame)."""
    import pandas as pd

    rows = {}
    for name, recs in (("DS1", config.DS1), ("DS2", config.DS2), ("All", config.ALL_RECORDS)):
        m = np.isin(data["record"], recs)
        rows[name] = np.bincount(data["y"][m], minlength=len(config.CLASSES))
    df = pd.DataFrame(rows, index=config.CLASSES).T
    df["Total"] = df.sum(axis=1)
    return df
