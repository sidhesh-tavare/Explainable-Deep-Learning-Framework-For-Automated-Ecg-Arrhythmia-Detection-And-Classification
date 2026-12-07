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


@keras.saving.register_keras_serializable(package="recreated")
class MCDropout(layers.Dropout):
    """Monte-Carlo dropout (Gal & Ghahramani 2016; used for rejection in Zhang 2024, CSV [33]): dropout stays ON at
    test time, so every forward pass drops a different 20% of units. Running T passes gives T slightly different
    answers; their spread = how unsure the model is. Only dropout is switched on; augmentation, noise and batch norm
    stay in inference mode."""

    def call(self, x, training=None):
        return super().call(x, training=True)


@keras.saving.register_keras_serializable(package="recreated")
class GradientReversal(layers.Layer):
    """Domain-adversarial trick (Ganin & Lempitsky 2015; patient-invariant features as in Jeong 2024, CSV [13]).
    Forward pass: identity. Backward pass: gradient multiplied by -lam. The patient head after this layer learns to
    guess the patient; the reversed gradient pushes the shared CNN features to make that guess HARD, i.e. to drop
    patient identity while the beat-class head keeps them useful for N/S/V/F."""

    def __init__(self, lam: float = 0.1, **kw):
        super().__init__(**kw)
        self.lam = lam

    def call(self, x):
        import tensorflow as tf
        lam = self.lam

        @tf.custom_gradient
        def _rev(t):
            return tf.identity(t), lambda dy: -lam * dy
        return _rev(x)

    def get_config(self):
        return {**super().get_config(), "lam": self.lam}


def make_joint_loss(n_classes: int = 4):
    """Loss for the adversarial model. y_true columns: [class, patient, class_weight]; y_pred = [class probs |
    patient probs]. loss = class_weight * CE(class) + CE(patient). The patient term trains the patient head; the
    gradient reversal layer turns it into 'forget the patient' for the shared CNN."""
    import keras.ops as K

    @keras.saving.register_keras_serializable(package="recreated", name="joint_loss")
    def joint_loss(y_true, y_pred):
        c = K.cast(y_true[:, 0], "int32")
        p = K.cast(y_true[:, 1], "int32")
        w = y_true[:, 2]
        ce_c = keras.losses.sparse_categorical_crossentropy(c, y_pred[:, :n_classes])
        ce_p = keras.losses.sparse_categorical_crossentropy(p, y_pred[:, n_classes:])
        return w * ce_c + ce_p

    @keras.saving.register_keras_serializable(package="recreated", name="accuracy")
    def accuracy(y_true, y_pred):
        c = K.cast(y_true[:, 0], "int32")
        return K.mean(K.cast(K.equal(K.cast(K.argmax(y_pred[:, :n_classes], axis=-1), "int32"), c), "float32"))
    return joint_loss, accuracy


def build_model(n_samples: int = 180, n_classes: int = 4, filters: int = 128, kernel: int = 10,
                blocks: int = 3, pool: int = 2, dropout: float = 0.2, dense: int = 512,
                n_rr: int = 0, rr_units: int = 16, n_channels: int = 1, augment: bool = False,
                noise_sd: float = 0.05, mc_dropout: bool = False, n_patients: int = 0,
                adv_lambda: float = 0.1) -> keras.Model:
    """n_rr=0, n_channels=1, augment=False -> the paper's model exactly.
    OUR extensions (not in the paper):
      n_rr>0       : second input of n_rr RR features -> Dense(rr_units, relu), concatenated with the flattened CNN
                     features before Dense(512). Same RR branch as the main pipeline's CNN + RR model.
      n_channels>1 : extra input channels per beat (template difference, neighbour beats; see train.build_inputs).
      augment      : BeatAugment + GaussianNoise(noise_sd), training only.
      mc_dropout   : dropout layers stay active at test time (MC dropout, for uncertainty); same weights.
      n_patients>0 : adversarial patient head (GradientReversal(adv_lambda) -> Dense64 -> Dense(n_patients)) on the
                     Dense(512) features; the output becomes [class probs | patient probs] (use make_joint_loss)."""
    Drop = MCDropout if mc_dropout else layers.Dropout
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
        x = Drop(dropout, name=f"b{b+1}_drop")(x)
        x = layers.BatchNormalization(name=f"b{b+1}_bn")(x)
    x = layers.Flatten(name="flatten")(x)
    inputs = inp
    if n_rr:
        rr_in = keras.Input(shape=(n_rr,), name="rr")
        r = layers.Dense(rr_units, activation="relu", name="rr_dense")(rr_in)
        x = layers.Concatenate(name="beat_plus_rr")([x, r])
        inputs = [inp, rr_in]
    feat = layers.Dense(dense, activation="relu", name="fc")(x)
    x = Drop(dropout, name="fc_drop")(feat)
    out = layers.Dense(n_classes, activation="softmax", name="out")(x)
    if n_patients:
        a = GradientReversal(adv_lambda, name="grad_reverse")(feat)
        a = layers.Dense(64, activation="relu", name="patient_dense")(a)
        a = layers.Dense(n_patients, activation="softmax", name="patient_out")(a)
        out = layers.Concatenate(name="class_and_patient")([out, a])
    name = "ahmed2023_1dcnn" + ("_rr" if n_rr else "") + (f"_ch{n_channels}" if n_channels > 1 else "") \
        + ("_aug" if augment else "") + ("_adv" if n_patients else "") + ("_mc" if mc_dropout else "")
    return keras.Model(inputs, out, name=name)


def legacy_adam(lr: float = 1e-3, decay: float = 1e-6) -> keras.optimizers.Optimizer:
    """Keras-2 `Adam(lr, decay)` applied lr_t = lr / (1 + decay * iterations), updated every batch.
    Keras 3 dropped `decay`; InverseTimeDecay with decay_steps=1 is the exact same formula."""
    sched = keras.optimizers.schedules.InverseTimeDecay(lr, decay_steps=1, decay_rate=decay)
    return keras.optimizers.Adam(learning_rate=sched)


def compile_model(model: keras.Model, lr: float = 1e-3, decay: float = 1e-6, n_classes: int = 0) -> keras.Model:
    """n_classes > 0 -> adversarial model: joint loss on y = [class, patient, class_weight]."""
    if n_classes:
        loss, acc = make_joint_loss(n_classes)
        model.compile(loss=loss, optimizer=legacy_adam(lr, decay), metrics=[acc])
    else:
        model.compile(loss="sparse_categorical_crossentropy", optimizer=legacy_adam(lr, decay),
                      metrics=["accuracy"])
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
    print("total params:", m.count_params())
