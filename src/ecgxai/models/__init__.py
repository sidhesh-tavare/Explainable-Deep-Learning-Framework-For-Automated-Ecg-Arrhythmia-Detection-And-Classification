"""Model builders. Every builder has the same signature:

    build(n_samples, n_classes=4, bn_momentum=0.9, use_rr=False, n_rr=3, rr_units=16) -> keras.Model

If use_rr is True the model takes two inputs, [beat (n, n_samples, 1), rr (n, n_rr)],
otherwise one input, beat. The last convolutional activation is always named
'gradcam_target' so that Grad-CAM (Objective 3) works on every model.
"""
from .cnn import build_cnn
from .cnn_lstm_rr import build_cnn_lstm
from .resnet import build_resnet

BUILDERS = {"cnn": build_cnn, "resnet": build_resnet, "cnn_lstm": build_cnn_lstm}


def build_model(arch, n_samples, n_classes=4, bn_momentum=0.9, use_rr=False, n_rr=3, rr_units=16):
    if arch not in BUILDERS:
        raise ValueError(f"Unknown arch '{arch}'. Choose from {sorted(BUILDERS)}")
    return BUILDERS[arch](n_samples, n_classes=n_classes, bn_momentum=bn_momentum,
                          use_rr=use_rr, n_rr=n_rr, rr_units=rr_units)
