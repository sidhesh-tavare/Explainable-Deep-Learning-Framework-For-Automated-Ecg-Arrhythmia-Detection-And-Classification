"""Tiny checks for the Ahmed 2023 reproduction.  Run:  python -m pytest code/recreated_paper -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NPZ = HERE / "data" / "ahmed2023_beats.npz"
needs_data = pytest.mark.skipif(not NPZ.exists(), reason="run build_dataset.py first")


@needs_data
def test_dataset_shape_labels_finite():
    d = np.load(NPZ)
    X, y = d["X"], d["y"]
    assert X.ndim == 2 and X.shape[1] == 180 and X.dtype == np.float32
    assert len(X) == len(y) == len(d["record"]) == len(d["r_peak"])
    assert set(np.unique(y)) == {0, 1, 2, 3}
    assert np.isfinite(X).all()
    assert len(np.unique(d["record"])) == 48


@needs_data
def test_split_sizes_follow_paper_rule():
    from train import split
    y = np.load(NPZ)["y"]
    tr, va, te, trval = split(y, 42)
    assert len(te) == int(np.ceil(0.25 * len(y)))            # sklearn rounds the test size up
    assert len(tr) == int(np.floor(0.8 * len(trval))) and len(tr) + len(va) == len(trval)
    assert not set(te) & set(trval)
    # stratified: every class proportion in test within 0.5 percentage points of the whole set
    for c in range(4):
        assert abs((y[te] == c).mean() - (y == c).mean()) < 0.005


def test_model_matches_algorithm_1():
    from model import build_model
    m = build_model()
    assert m.output_shape == (None, 4)
    assert m.get_layer("gradcam_target").output.shape[1:] == (13, 128)
    assert m.count_params() == 1_218_564


# ---- extensions (not in the paper): inter-patient split and RR features ----
RR_NPZ = HERE / "data" / "ahmed2023_rr.npz"


@needs_data
def test_inter_split_has_no_shared_patients():
    from train import DS1, DS2, inter_split
    rec = np.load(NPZ)["record"]
    tr, va, te, trval = inter_split(rec, 42)
    assert set(np.unique(rec[trval])) <= set(DS1) and set(np.unique(rec[te])) == set(DS2)
    assert not set(np.unique(rec[trval])) & set(np.unique(rec[te]))     # no patient in both
    assert len(tr) + len(va) == len(trval) and len(va) == len(trval) - int(np.floor(0.8 * len(trval)))


@pytest.mark.skipif(not RR_NPZ.exists(), reason="run add_rr_features.py first")
def test_rr_features_aligned_and_s_beats_early():
    d, rr = np.load(NPZ), np.load(RR_NPZ)["rr"]
    assert rr.shape == (len(d["y"]), 5) and np.isfinite(rr).all()
    assert np.median(rr[d["y"] == 1, 0]) < 0.85 < np.median(rr[d["y"] == 0, 0])   # S beats come early


def test_rr_model_two_inputs_and_paper_model_unchanged():
    from model import build_model
    m = build_model(n_rr=5)
    assert len(m.inputs) == 2 and m.output_shape == (None, 4)
    assert build_model().count_params() == 1_218_564


# ---- proposed model (ours): template-difference channel, neighbour beats, augmentation ----
@needs_data
def test_dataset_sorted_so_neighbours_are_adjacent_beats():
    d = np.load(NPZ)
    order = np.lexsort((d["r_peak"], d["record"]))
    assert np.array_equal(order, np.arange(len(order)))


def test_build_inputs_channels():
    from train import build_inputs
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 180)).astype(np.float32)
    rec = np.array([100, 100, 100, 101, 101, 101])
    assert build_inputs(X, rec, False, False).shape == (6, 180, 1)
    Z = build_inputs(X, rec, True, True)
    assert Z.shape == (6, 180, 4)
    np.testing.assert_allclose(Z[:3, :, 1], X[:3] - np.median(X[:3], axis=0), atol=1e-6)
    assert np.array_equal(Z[1, :, 2], X[0]) and np.array_equal(Z[1, :, 3], X[2])    # prev / next beat
    assert np.array_equal(Z[3, :, 2], X[3]) and np.array_equal(Z[2, :, 3], X[2])    # no crossing records


def test_proposed_model_builds_and_augment_is_train_only():
    from model import build_model
    m = build_model(n_rr=5, n_channels=4, augment=True)
    x = [np.ones((2, 180, 4), np.float32), np.ones((2, 5), np.float32)]
    assert m.output_shape == (None, 4)
    np.testing.assert_allclose(m(x, training=False), m(x, training=False))   # deterministic at test time
    assert m.get_layer("gradcam_target") is not None


@needs_data
def test_record_wise_validation_is_whole_ds1_patients():
    from train import DS1, DS2, inter_split_records
    d = np.load(NPZ)
    tr, va, te, trval, vr = inter_split_records(d["record"], d["y"], 42)
    assert len(vr) == 4 and set(vr) <= set(DS1)
    assert not set(np.unique(d["record"][tr])) & set(np.unique(d["record"][va]))   # no patient in train and val
    assert set(np.unique(d["record"][te])) == set(DS2) and len(tr) + len(va) == len(trval)
    assert set(np.unique(d["y"][va])) == {0, 1, 2, 3}


def test_gradient_reversal_flips_gradient():
    import tensorflow as tf
    from model import GradientReversal
    layer = GradientReversal(0.3)
    x = tf.constant([[1.0, -2.0]])
    with tf.GradientTape() as tape:
        tape.watch(x)
        out = layer(x)
        loss = tf.reduce_sum(out * tf.constant([[2.0, 5.0]]))
    np.testing.assert_allclose(out.numpy(), x.numpy())                       # forward: identity
    np.testing.assert_allclose(tape.gradient(loss, x).numpy(), [[-0.6, -1.5]])  # backward: -lam * dy


def test_mc_dropout_model_shares_weights_and_varies():
    from model import build_model
    kw = dict(n_rr=5, n_channels=4, augment=True)
    det, mc = build_model(**kw), build_model(mc_dropout=True, **kw)
    mc.set_weights(det.get_weights())                                         # same weight layout as P3
    x = [np.random.RandomState(0).randn(8, 180, 4).astype("float32"), np.ones((8, 5), "float32")]
    a, b = mc.predict(x, verbose=0), mc.predict(x, verbose=0)
    assert not np.allclose(a, b)                                              # dropout active at test time
    np.testing.assert_allclose(det.predict(x, verbose=0), det.predict(x, verbose=0))  # normal model deterministic


def test_adversarial_model_output_layout():
    from model import build_model
    m = build_model(n_rr=5, n_channels=4, n_patients=22)
    assert m.output_shape == (None, 4 + 22)
