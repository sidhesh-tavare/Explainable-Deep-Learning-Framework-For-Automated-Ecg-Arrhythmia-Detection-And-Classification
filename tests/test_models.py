import numpy as np
import pytest

from ecgxai import config
from ecgxai.train import class_weights

tf = pytest.importorskip("tensorflow")
from ecgxai.models import build_model  # noqa: E402


@pytest.mark.parametrize("arch,use_rr", [("cnn", False), ("resnet", False), ("cnn_lstm", True),
                                         ("cnn_lstm", False), ("cnn", True)])
def test_models_build_and_predict(arch, use_rr):
    m = build_model(arch, config.WIN_LEN, n_classes=4, use_rr=use_rr)
    x = np.random.randn(3, config.WIN_LEN, 1).astype("float32")
    feed = [x, np.ones((3, 3), "float32")] if use_rr else x
    p = m.predict(feed, verbose=0)
    assert p.shape == (3, 4)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5)
    m.get_layer("gradcam_target")       # Grad-CAM layer must exist for Objective 3


def test_rr_branch_and_extended_features():
    from ecgxai.train import rr_matrix

    data = {"rr": np.array([[0.8, 1.2, 1.0], [1.0, 1.0, 1.0]], "float32")}
    ext = rr_matrix(data, np.arange(2), "extended")
    np.testing.assert_allclose(ext[0], [0.8, 1.2, 1.0, 0.8, 1.5], rtol=1e-6)
    m = build_model("cnn_lstm", config.WIN_LEN, use_rr=True, n_rr=5, rr_units=16)
    m.get_layer("rr_dense")
    m0 = build_model("cnn_lstm", config.WIN_LEN, use_rr=True, n_rr=3, rr_units=0)
    assert "rr_dense" not in [layer.name for layer in m0.layers]


def test_baseline_cnn_param_count_matches_report():
    # Report Table 4: 44,741 params for 5 classes; with 4 classes the last Dense loses 65 -> 44,676
    assert build_model("cnn", 187, n_classes=5).count_params() == 44741
    assert build_model("cnn", config.WIN_LEN, n_classes=4).count_params() == 44676


def test_sqrt_weights_match_report_table7():
    # Report Table 7 training counts (5 classes): balanced N=0.24, F=27.31; sqrt N=0.49, F=5.23
    counts = [57977, 1778, 4630, 513, 5145]
    y = np.concatenate([np.full(c, i) for i, c in enumerate(counts)])
    b, s = class_weights(y, 5, "balanced"), class_weights(y, 5, "sqrt")
    np.testing.assert_allclose([b[0], b[3]], [0.24, 27.31], atol=0.01)
    np.testing.assert_allclose([s[0], s[3]], [0.49, 5.23], atol=0.01)
