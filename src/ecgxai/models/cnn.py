"""Baseline 1D CNN (ported from V1/V2 `build_cnn`; report Table 4)."""
from tensorflow.keras import layers

from .common import cnn_front_end, head, inputs


def build_cnn(n_samples, n_classes=4, bn_momentum=0.9, use_rr=False, n_rr=3, rr_units=16):
    beat, rr = inputs(n_samples, use_rr, n_rr)
    x = cnn_front_end(beat, bn_momentum)
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    return head(x, rr, n_classes, beat, "baseline_1d_cnn", rr_units)
