"""Raw MIT-BIH -> data/ahmed2023_beats.npz + data/class_counts.csv, following Ahmed et al. 2023, section 3.2 (PDF p.5).

Paper steps (p.5) and how each is done here:
  1. lead II signal of every record -> MLII; records 102/104 have no MLII, so channel 0 (V5) is used (choice).
  2. "scale so all signals have the same mean and SD" -> z-score of the whole record (choice).
  3. R peaks with XQRS (wfdb.processing.xqrs_detect). XQRS output is identical on raw and z-scored signals.
  4. 180-sample window centred on each detected peak: x[r-90 : r+90]. Windows past the record edge are dropped.
  5. label from the cardiologist annotations: the window must contain exactly ONE annotation (any symbol,
     including rhythm/noise marks); that symbol is mapped to N/S/V/F (Table 1). Windows with 0 or >=2
     annotations, and symbols outside Table 1 (paced '/', 'f', '!', '+', ...), are dropped; Q (unknown) is dropped (p.6).
     This rule was chosen because it reproduces V, F and Q of Table 1 almost exactly (see README, variant table).

Usage:
    python build_dataset.py [--raw-dir PATH] [--out-dir PATH] [--variants] [--workers 6]
--variants also writes data/variant_counts.csv (class counts of the alternative readings vs Table 1).
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
import yaml
from wfdb import processing

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
CLASSES = CFG["data"]["classes"]
SYM2CLASS = {s: c for c, syms in CFG["data"]["aami_map"].items() for s in syms}
HALF = CFG["data"]["window"] // 2
PAPER = CFG["paper_targets"]["class_counts"]
BEAT_SYMBOLS = set(SYM2CLASS) | {"/", "f", "Q", "!"}  # wfdb beat codes present in MIT-BIH
PACED = {"102", "104", "107", "217"}
NO_MLII = {"102", "104"}

DEFAULT_RAW = Path(os.environ.get("RP_RAW_DIR", HERE.parent / "data" / "raw" / "mitdb"))
DEFAULT_OUT = Path(os.environ.get("RP_DATA_DIR", HERE / "data"))


def read_record(raw_dir: Path, rec: str):
    r = wfdb.rdrecord(str(raw_dir / rec))
    ch = r.sig_name.index("MLII") if "MLII" in r.sig_name else 0
    x = r.p_signal[:, ch].astype(np.float64)
    x = (x - x.mean()) / x.std()                       # step 2: per-record z-score
    a = wfdb.rdann(str(raw_dir / rec), "atr")
    return x, r.fs, np.asarray(a.sample), np.asarray(a.symbol), r.sig_name[ch]


def _xqrs(args):
    raw_dir, rec = args
    x, fs, *_ = read_record(raw_dir, rec)
    return rec, np.asarray(processing.xqrs_detect(sig=x, fs=fs, verbose=False), dtype=np.int64)


def xqrs_peaks(raw_dir: Path, records: list[str], cache: Path, workers: int) -> dict[str, np.ndarray]:
    """XQRS on every record (about 80 s with 6 workers). Cached, because it is the slow step."""
    if cache.exists():
        c = np.load(cache)
        if set(records) <= set(c.files):
            return {r: c[r] for r in records}
    with Pool(workers) as pool:
        peaks = dict(pool.map(_xqrs, [(raw_dir, r) for r in records]))
    np.savez(cache, **peaks)
    return peaks


def label_single_annotation(peaks, ann_s, ann_sym, n, keep_symbols=None):
    """For each peak: window [p-HALF, p+HALF) must lie inside the record and contain exactly one
    annotation (of the symbols in keep_symbols, or of any symbol if None). Returns (peaks, symbols)."""
    if keep_symbols is not None:
        k = np.isin(ann_sym, list(keep_symbols))
        ann_s, ann_sym = ann_s[k], ann_sym[k]
    p = peaks[(peaks >= HALF) & (peaks + HALF <= n)]
    i0 = np.searchsorted(ann_s, p - HALF, "left")
    i1 = np.searchsorted(ann_s, p + HALF, "left")
    one = (i1 - i0) == 1
    return p[one], ann_sym[i0[one]]


def label_nearest(peaks, ann_s, ann_sym, n, tol):
    """Alternative reading: each peak takes the nearest beat annotation within tol samples."""
    k = np.isin(ann_sym, list(BEAT_SYMBOLS))
    ann_s, ann_sym = ann_s[k], ann_sym[k]
    p = peaks[(peaks >= HALF) & (peaks + HALF <= n)]
    j = np.clip(np.searchsorted(ann_s, p), 1, len(ann_s) - 1)
    left_closer = (p - ann_s[j - 1]) <= (ann_s[j] - p)
    j = np.where(left_closer, j - 1, j)
    ok = np.abs(ann_s[j] - p) <= tol
    return p[ok], ann_sym[j[ok]]


def label_annotation_peaks(_rec, ann_s, ann_sym, n):
    """Alternative reading: skip XQRS, centre the window on every annotated beat."""
    k = (ann_s >= HALF) & (ann_s + HALF <= n)
    return ann_s[k], ann_sym[k]


def counts(symbols) -> dict:
    c = {k: 0 for k in CLASSES + ["Q"]}
    for s in symbols:
        if s in SYM2CLASS:
            c[SYM2CLASS[s]] += 1
        elif s == "Q":
            c["Q"] += 1
    return c


def variant_table(raw_dir, records, peaks) -> pd.DataFrame:
    recs = {r: read_record(raw_dir, r) for r in records}
    rules = {
        "A annotation R-peaks (no XQRS)": label_annotation_peaks,
        "B XQRS, nearest beat ann. within 0.05 s": lambda r, s, y, n: label_nearest(peaks[r], s, y, n, 18),
        "C XQRS, nearest beat ann. within 0.10 s": lambda r, s, y, n: label_nearest(peaks[r], s, y, n, 36),
        "D XQRS, exactly one BEAT ann. in window": lambda r, s, y, n: label_single_annotation(peaks[r], s, y, n, BEAT_SYMBOLS),
        "E XQRS, exactly one ann. (any) in window [CHOSEN]": lambda r, s, y, n: label_single_annotation(peaks[r], s, y, n),
    }
    subsets = {"all 48": records, "no 102/104": [r for r in records if r not in NO_MLII],
               "no paced (44)": [r for r in records if r not in PACED]}
    rows = []
    for rule_name, fn in rules.items():
        for sub_name, sub in subsets.items():
            if sub_name != "all 48" and not rule_name.startswith("E"):
                continue
            syms = []
            for r in sub:
                x, fs, s, y, _ = recs[r]
                syms.extend(fn(r, s, y, len(x))[1])
            c = counts(syms)
            row = {"variant": rule_name, "records": sub_name, **c, "total_NSVF": sum(c[k] for k in CLASSES)}
            row["abs_diff_vs_paper"] = sum(abs(c[k] - PAPER[k]) for k in CLASSES)
            rows.append(row)
    paper = {"variant": "PAPER Table 1 (p.5)", "records": "48", **{k: PAPER[k] for k in CLASSES},
             "Q": PAPER["unknown_dropped"], "total_NSVF": PAPER["total"], "abs_diff_vs_paper": 0}
    return pd.DataFrame([paper] + rows)


def build(raw_dir: Path, out_dir: Path, workers: int, variants: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    records = sorted(p.stem for p in raw_dir.glob("*.hea"))
    if len(records) != 48:
        print(f"WARNING: found {len(records)} records in {raw_dir}, expected 48")
    peaks = xqrs_peaks(raw_dir, records, out_dir / "xqrs_peaks.npz", workers)

    X, y, rec_ids, rpos, leads = [], [], [], [], {}
    for r in records:
        x, fs, s, sym, lead = read_record(raw_dir, r)
        leads[r] = lead
        p, labs = label_single_annotation(peaks[r], s, sym, len(x))
        keep = np.isin(labs, list(SYM2CLASS))        # drops Q, paced and non-beat symbols
        p, labs = p[keep], labs[keep]
        idx = p[:, None] + np.arange(-HALF, HALF)[None, :]
        X.append(x[idx].astype(np.float32))
        y.append(np.array([CLASSES.index(SYM2CLASS[t]) for t in labs], dtype=np.int64))
        rec_ids.append(np.full(len(p), int(r), dtype=np.int32))
        rpos.append(p.astype(np.int64))
    X, y = np.concatenate(X), np.concatenate(y)
    rec_ids, rpos = np.concatenate(rec_ids), np.concatenate(rpos)
    npz = out_dir / "ahmed2023_beats.npz"
    np.savez_compressed(npz, X=X, y=y, record=rec_ids, r_peak=rpos, classes=np.array(CLASSES))

    ours = np.bincount(y, minlength=len(CLASSES))
    rows = [{"class": c, "ours": int(n), "paper": PAPER[c], "diff": int(n) - PAPER[c],
             "diff_pct": round(100 * (int(n) - PAPER[c]) / PAPER[c], 2)} for c, n in zip(CLASSES, ours)]
    rows.append({"class": "total", "ours": int(ours.sum()), "paper": PAPER["total"],
                 "diff": int(ours.sum()) - PAPER["total"],
                 "diff_pct": round(100 * (int(ours.sum()) - PAPER["total"]) / PAPER["total"], 2)})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "class_counts.csv", index=False)
    print(f"saved {npz}  X{X.shape}  (non-MLII leads used: { {r: l for r, l in leads.items() if l != 'MLII'} })")
    print(table.to_string(index=False))

    if variants:
        vt = variant_table(raw_dir, records, peaks)
        vt.to_csv(out_dir / "variant_counts.csv", index=False)
        print("\nVariant table (Table 1 target in the first row):")
        print(vt.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--variants", action="store_true")
    a = ap.parse_args()
    build(a.raw_dir, a.out_dir, a.workers, a.variants)
