"""Grad-CAM for 1D models (ported from V2 cell 26). Not used in Milestone 1; ready for Objective 3.

Extended so that two-input models ([beat, rr]) also work: pass `rr` for those.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras


def grad_cam(model, beat, class_idx, layer_name="gradcam_target", rr=None):
    grad_model = keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])
    x = tf.convert_to_tensor(np.asarray(beat).reshape(1, -1, 1), dtype=tf.float32)
    feed = [x, tf.convert_to_tensor(np.asarray(rr).reshape(1, -1), dtype=tf.float32)] if rr is not None else x
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(feed, training=False)
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)                 # (1, steps, channels)
    alpha = tf.reduce_mean(grads, axis=1, keepdims=True)   # one weight per channel
    cam = tf.nn.relu(tf.reduce_sum(alpha * conv_out, axis=-1))[0].numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    steps = np.linspace(0, len(beat) - 1, len(cam))
    return np.interp(np.arange(len(beat)), steps, cam)
