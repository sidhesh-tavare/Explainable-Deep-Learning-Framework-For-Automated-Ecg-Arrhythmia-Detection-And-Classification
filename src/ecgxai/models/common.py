from tensorflow import keras
from tensorflow.keras import layers


def inputs(n_samples, use_rr, n_rr):
    beat = keras.Input(shape=(n_samples, 1), name="beat")
    rr = keras.Input(shape=(n_rr,), name="rr") if use_rr else None
    return beat, rr


def cnn_front_end(x, bn_momentum):
    """V1/V2 convolutional front end: 3 x (Conv1D -> BN -> ReLU -> MaxPool 2)."""
    for i, (filters, kernel) in enumerate([(32, 7), (64, 5), (128, 3)], start=1):
        x = layers.Conv1D(filters, kernel, padding="same", name=f"conv{i}")(x)
        x = layers.BatchNormalization(momentum=bn_momentum, name=f"bn{i}")(x)
        x = layers.Activation("relu", name="gradcam_target" if i == 3 else f"relu{i}")(x)
        x = layers.MaxPooling1D(2, name=f"pool{i}")(x)
    return x


def head(features, rr, n_classes, beat, name, rr_units=16):
    """Optional RR path -> Dense 64 -> Dropout 0.3 -> softmax.

    rr_units > 0: RR goes through its own Dense(rr_units, ReLU) branch before the concatenation, so the
    few RR numbers are not drowned out by the 64-128 waveform features (added 2026-11-11 after the first
    inter-patient runs showed the model ignoring raw concatenated RR). rr_units = 0: the original direct concat.
    """
    x = features
    if rr is not None:
        r = layers.Dense(rr_units, activation="relu", name="rr_dense")(rr) if rr_units else rr
        x = layers.Concatenate(name="concat_rr")([x, r])
    x = layers.Dense(64, activation="relu", name="dense")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    out = layers.Dense(n_classes, activation="softmax", name="class_probs")(x)
    model_inputs = [beat, rr] if rr is not None else beat
    return keras.Model(model_inputs, out, name=name + ("_rr" if rr is not None else ""))
