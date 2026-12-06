"""1D-CNN of Ahmed et al. 2023 (Mathematics 11:562), Algorithm 1 (PDF p.7) + Table 2 (PDF p.8).

Algorithm 1, line by line:
    for block in blocks (3 blocks A, B, C; Figure 4, PDF p.8):
        Conv1D(filter=128, kernel=10, relu)
        Conv1D(filter=128, kernel=10, relu)
        MaxPooling1D(2)
        Dropout(0.2)
        BatchNormalization()
    Flatten -> Dense(512, relu) -> Dropout(0.2) -> Dense(4, softmax)
    compile(loss='sparse_categorical_crossentropy', Adam(lr=0.001, decay=1e-6))

Keras defaults are kept where the paper is silent (padding='valid', pool stride = pool size).
The 6th (last) conv activation is a separate layer named 'gradcam_target' so Grad-CAM can hook it
later; mathematically it is identical to Conv1D(..., activation='relu').
"""
from __future__ import annotations

import keras
from keras import layers


@keras.saving.register_keras_serializable(package="recreated")
class BeatAugment(layers.Layer):
    """PROPOSED-model extension, active only while training (identity at test time):
    every beat is multiplied by a random amplitude in [1-scale, 1+scale] and shifted by a random baseline offset
    in [-shift, +shift]. Imitates patient-to-patient differences in QRS height and baseline that a new patient
    brings (z-scored units). Gaussian noise is added by a separate keras GaussianNoise layer."""

    def __init__(self, scale: float = 0.2, shift: float = 0.1, seed: int = 42, **kw):
        super().__init__(**kw)
        self.scale, self.shift, self.seed = scale, shift, seed
        self.gen = keras.random.SeedGenerator(seed)

    def call(self, x, training=None):
        if not training:
            return x
        n = keras.ops.shape(x)[0]
        a = keras.random.uniform((n, 1, 1), 1 - self.scale, 1 + self.scale, seed=self.gen)
        b = keras.random.uniform((n, 1, 1), -self.shift, self.shift, seed=self.gen)
        return x * a + b

    def get_config(self):
        return {**super().get_config(), "scale": self.scale, "shift": self.shift, "seed": self.seed}


def build_model(n_samples: int = 180, n_classes: int = 4, filters: int = 128, kernel: int = 10,
                blocks: int = 3, pool: int = 2, dropout: float = 0.2, dense: int = 512,
                n_rr: int = 0, rr_units: int = 16, n_channels: int = 1, augment: bool = False,
                noise_sd: float = 0.05) -> keras.Model:
    """n_rr=0, n_channels=1, augment=False -> the paper's model exactly.
    OUR extensions (not in the paper):
      n_rr>0       : second input of n_rr RR features -> Dense(rr_units, relu), concatenated with the flattened CNN
                     features before Dense(512). Same RR branch as the main pipeline's CNN + RR model.
      n_channels>1 : extra input channels per beat (template difference, neighbour beats; see train.build_inputs).
      augment      : BeatAugment + GaussianNoise(noise_sd), training only."""
    inp = keras.Input(shape=(n_samples, n_channels), name="beat")
    x = inp
    if augment:
        x = BeatAugment(name="augment")(x)
        x = layers.GaussianNoise(noise_sd, name="augment_noise")(x)
    for b in range(blocks):
        x = layers.Conv1D(filters, kernel, activation="relu", name=f"b{b+1}_conv1")(x)
        last = b == blocks - 1
        # last conv: linear conv + named ReLU layer, so its output can be read by Grad-CAM
        x = layers.Conv1D(filters, kernel, activation=None if last else "relu", name=f"b{b+1}_conv2")(x)
        if last:
            x = layers.Activation("relu", name="gradcam_target")(x)
        x = layers.MaxPooling1D(pool, name=f"b{b+1}_pool")(x)
        x = layers.Dropout(dropout, name=f"b{b+1}_drop")(x)
        x = layers.BatchNormalization(name=f"b{b+1}_bn")(x)
    x = layers.Flatten(name="flatten")(x)
    inputs = inp
    if n_rr:
        rr_in = keras.Input(shape=(n_rr,), name="rr")
        r = layers.Dense(rr_units, activation="relu", name="rr_dense")(rr_in)
        x = layers.Concatenate(name="beat_plus_rr")([x, r])
        inputs = [inp, rr_in]
    x = layers.Dense(dense, activation="relu", name="fc")(x)
    x = layers.Dropout(dropout, name="fc_drop")(x)
    out = layers.Dense(n_classes, activation="softmax", name="out")(x)
    name = "ahmed2023_1dcnn" + ("_rr" if n_rr else "") + (f"_ch{n_channels}" if n_channels > 1 else "") \
        + ("_aug" if augment else "")
    return keras.Model(inputs, out, name=name)


def legacy_adam(lr: float = 1e-3, decay: float = 1e-6) -> keras.optimizers.Optimizer:
    """Keras-2 `Adam(lr, decay)` applied lr_t = lr / (1 + decay * iterations), updated every batch.
    Keras 3 dropped `decay`; InverseTimeDecay with decay_steps=1 is the exact same formula."""
    sched = keras.optimizers.schedules.InverseTimeDecay(lr, decay_steps=1, decay_rate=decay)
    return keras.optimizers.Adam(learning_rate=sched)


def compile_model(model: keras.Model, lr: float = 1e-3, decay: float = 1e-6) -> keras.Model:
    model.compile(loss="sparse_categorical_crossentropy", optimizer=legacy_adam(lr, decay),
                  metrics=["accuracy"])
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
    print("total params:", m.count_params())
