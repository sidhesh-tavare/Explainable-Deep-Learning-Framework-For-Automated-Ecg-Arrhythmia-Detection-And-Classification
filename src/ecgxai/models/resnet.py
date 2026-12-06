"""Residual 1D CNN (V2 experiment E5, best preliminary model), kept as a comparison model."""
from tensorflow.keras import layers

from .common import head, inputs


def build_resnet(n_samples, n_classes=4, bn_momentum=0.9, use_rr=False, n_rr=3, rr_units=16):
    beat, rr = inputs(n_samples, use_rr, n_rr)
    x = layers.Conv1D(32, 7, padding="same", name="stem_conv")(beat)
    x = layers.BatchNormalization(momentum=bn_momentum, name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)
    for i, filters in enumerate([32, 64, 128], start=1):
        shortcut = x
        if int(shortcut.shape[-1]) != filters:        # match the number of channels
            shortcut = layers.Conv1D(filters, 1, padding="same", name=f"res{i}_shortcut")(shortcut)
        y = layers.Conv1D(filters, 5, padding="same", name=f"res{i}_conv_a")(x)
        y = layers.BatchNormalization(momentum=bn_momentum, name=f"res{i}_bn_a")(y)
        y = layers.Activation("relu", name=f"res{i}_relu_a")(y)
        y = layers.Conv1D(filters, 5, padding="same", name=f"res{i}_conv_b")(y)
        y = layers.BatchNormalization(momentum=bn_momentum, name=f"res{i}_bn_b")(y)
        x = layers.Add(name=f"res{i}_add")([shortcut, y])
        x = layers.Activation("relu", name="gradcam_target" if i == 3 else f"res{i}_relu_out")(x)
        x = layers.MaxPooling1D(2, name=f"res{i}_pool")(x)
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    return head(x, rr, n_classes, beat, "residual_1d_cnn", rr_units)
