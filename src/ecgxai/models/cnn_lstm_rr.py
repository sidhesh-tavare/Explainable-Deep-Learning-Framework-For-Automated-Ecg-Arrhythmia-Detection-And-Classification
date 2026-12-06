"""Proposed hybrid: CNN front end -> LSTM(64) -> [last hidden state ++ RR features] -> Dense 64 -> softmax.

As described in the report's Methodology ("Classification Model"): the CNN learns local
waveform shape, the LSTM reads the sequence of conv features in time order, and the RR
features give the beat timing that separates S beats from N beats.
"""
from tensorflow.keras import layers

from .common import cnn_front_end, head, inputs


def build_cnn_lstm(n_samples, n_classes=4, bn_momentum=0.9, use_rr=True, n_rr=3, rr_units=16, lstm_units=64):
    beat, rr = inputs(n_samples, use_rr, n_rr)
    x = cnn_front_end(beat, bn_momentum)              # (31 steps, 128 channels) for 252-sample beats
    x = layers.LSTM(lstm_units, name="lstm")(x)       # last hidden state
    return head(x, rr, n_classes, beat, "cnn_lstm", rr_units)
