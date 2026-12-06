"""RR-interval features for every beat of data/ahmed2023_beats.npz -> data/ahmed2023_rr.npz (extension, NOT in the paper).

Why: the paper's CNN sees one 0.5 s beat only, so it cannot know a beat came EARLY - the defining sign of an
S (supraventricular premature) beat. RR = time between consecutive R peaks. Same 5 features as the main
pipeline's best inter-patient model (code/src/ecgxai, rr_set 'extended'; CNN + RR = 52.67% macro F1):
    pre / mean, post / mean, local / mean, pre / local, post / pre
mean = the record's mean RR (removes each patient's own heart rate), local = mean of the last 10 pre-RRs.
R peaks are the record's XQRS peaks (data/xqrs_peaks.npz, the same peaks the beats were cut around).

Usage:  python add_rr_features.py      (run after build_dataset.py)
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FS = 360
LOCAL_BEATS = 10


def record_rr(peaks: np.ndarray):
    """(pre, post, local) in seconds for every peak; first/last peak borrow their only neighbour."""
    rr = np.diff(peaks) / FS
    pre = np.concatenate([[rr[0]], rr])           # peak 0 has no previous beat -> use its post
    post = np.concatenate([rr, [rr[-1]]])         # last peak has no next beat -> use its pre
    csum = np.concatenate([[0.0], np.cumsum(pre)])
    i = np.arange(len(peaks))
    lo = np.maximum(i + 1 - LOCAL_BEATS, 0)
    local = (csum[i + 1] - csum[lo]) / (i + 1 - lo)  # mean of the last <=10 pre-RRs, current included
    return pre, post, local, rr.mean()


def main():
    d = np.load(HERE / "data" / "ahmed2023_beats.npz")
    cache = np.load(HERE / "data" / "xqrs_peaks.npz")
    rec, rp = d["record"], d["r_peak"]
    rr = np.zeros((len(rec), 5), np.float32)
    for r in np.unique(rec):
        peaks = cache[str(r)]
        pre, post, local, mean = record_rr(peaks)
        m = rec == r
        pos = np.searchsorted(peaks, rp[m])
        assert np.array_equal(peaks[pos], rp[m]), f"record {r}: beat peaks not in the XQRS cache"
        p, q, l = pre[pos], post[pos], local[pos]
        rr[m] = np.stack([p / mean, q / mean, l / mean, p / l, q / p], axis=1)
    assert np.isfinite(rr).all()
    np.savez_compressed(HERE / "data" / "ahmed2023_rr.npz", rr=rr,
                        names=np.array(["pre/mean", "post/mean", "local/mean", "pre/local", "post/pre"]))
    names = ["N", "S", "V", "F"]
    print("median pre/mean RR by class (S should be < 1 = early):")
    for c in range(4):
        print(f"  {names[c]}: {np.median(rr[d['y'] == c, 0]):.3f}")
    print("saved", HERE / "data" / "ahmed2023_rr.npz", rr.shape)


if __name__ == "__main__":
    main()
