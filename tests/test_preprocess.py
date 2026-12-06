import numpy as np

from ecgxai import config
from ecgxai.data.preprocess import bandpass, rr_features, zscore


# ---------- unit tests (no data needed) ----------
def test_record_lists():
    assert len(config.DS1) == 22 and len(config.DS2) == 22
    assert not set(config.DS1) & set(config.DS2)
    assert not set(config.PACED_RECORDS) & set(config.ALL_RECORDS)
    assert config.WIN_LEN == 252


def test_aami_map_has_four_classes():
    assert set(config.AAMI_MAP.values()) == set(config.CLASSES)
    assert "Q" not in config.AAMI_MAP and "/" not in config.AAMI_MAP


def test_rr_features_worked_example():
    # Study Guide 1.x example: R peaks 1000, 1290, 1574, 1760, 2120 at 360 Hz
    r = np.array([1000, 1290, 1574, 1760, 2120])
    idx, rr = rr_features(r, fs=360, local_beats=10)
    assert list(idx) == [1, 2, 3]                       # first and last beat dropped
    np.testing.assert_allclose(rr[0, :2], [290 / 360, 284 / 360])
    np.testing.assert_allclose(rr[2, :2], [186 / 360, 360 / 360])
    np.testing.assert_allclose(rr[2, 2], np.mean([290, 284, 186]) / 360)   # local = mean of previous pre-RRs


def test_bandpass_removes_baseline_and_keeps_shape():
    t = np.arange(0, 10, 1 / 360)
    qrs_like = np.sin(2 * np.pi * 10 * t)
    drift = 2 * np.sin(2 * np.pi * 0.1 * t)
    out = bandpass(qrs_like + drift)
    assert out.shape == t.shape
    assert np.abs(out - qrs_like)[360:-360].max() < 0.2   # 0.1 Hz drift gone, 10 Hz kept


def test_zscore():
    x = zscore(np.random.RandomState(0).randn(5, 252) * 3 + 7)
    np.testing.assert_allclose(x.mean(axis=1), 0, atol=1e-6)
    np.testing.assert_allclose(x.std(axis=1), 1, atol=1e-6)


# ---------- tests on the real processed dataset ----------
def test_dataset_contract(beats):
    n = len(beats["y"])
    assert beats["X"].shape == (n, config.WIN_LEN)
    assert beats["rr"].shape == (n, 3) and beats["rr_sec"].shape == (n, 3)
    assert set(np.unique(beats["y"])) <= {0, 1, 2, 3}
    assert np.all(beats["rr"] > 0) and np.all(np.isfinite(beats["X"]))
    assert not np.isin(beats["record"], config.PACED_RECORDS).any()
    assert set(np.unique(beats["record"])) == set(config.ALL_RECORDS)


def test_class_counts_plausible(beats):
    """Loose sanity range around the de Chazal DS1/DS2 counts (exact values depend on edge drops)."""
    for recs, lo in ((config.DS1, (44000, 800, 3500, 380)), (config.DS2, (43000, 1700, 3000, 350))):
        counts = np.bincount(beats["y"][np.isin(beats["record"], recs)], minlength=4)
        assert np.all(counts >= lo), counts
