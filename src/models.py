"""Model builders: the float baseline MLP and its HGQ2 quantized version.

Architecture = the standard hls4ml jet-tagging benchmark:
16 inputs -> Dense 64 -> Dense 32 -> Dense 32 (ReLU) -> Dense 5 (softmax).
"""

import math

import keras
import numpy as np
from hgq.config import QuantizerConfig
from hgq.constraints import Constant
from hgq.layers import QDense
from hgq.quantizer.internal.fixed_point_quantizer import get_fixed_quantizer
from hgq.utils import trace_minmax
from keras import layers, regularizers

from src.data import scale
from src.drift import random_drift

N_FEATURES = 16
N_CLASSES = 5
HIDDEN = (64, 32, 32)


def build_float_mlp(seed, n_features=N_FEATURES, n_classes=N_CLASSES, l1=1e-4):
    """Return a compiled float MLP. `seed` fixes Python, NumPy and backend RNGs.

    The lecun_uniform init and small L1 penalty follow the hls4ml tutorial.
    """
    keras.utils.set_random_seed(seed)
    model = keras.Sequential(name="float_mlp")
    model.add(keras.Input(shape=(n_features,)))
    for i, units in enumerate(HIDDEN):
        model.add(layers.Dense(units, activation="relu",
                               kernel_initializer="lecun_uniform",
                               kernel_regularizer=regularizers.l1(l1),
                               name=f"fc{i + 1}"))
    model.add(layers.Dense(n_classes, activation="softmax",
                           kernel_initializer="lecun_uniform",
                           kernel_regularizer=regularizers.l1(l1),
                           name="output"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def train(model, X_train, y_train, epochs=30, batch_size=1024, verbose=2):
    """Fit with 25% of the training set held out for validation.

    Early stopping watches validation loss and keeps the best weights, so the
    test set is never used for any training decision.
    """
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True)
    return model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
                     validation_split=0.25, shuffle=True,
                     callbacks=[stop], verbose=verbose)


def _fixed_width(place, bits, signed, per_feature=False, range_mode="max", start=2):
    """Quantizer with a fixed total width of `bits`, sign bit included.

    HGQ2 can learn bit widths. We switch that off: the Constant constraint
    pins the width and br=None removes the penalty that would shrink it.
    HGQ2's b0 does not count the sign bit, hence bits - 1 for signed values.

    Integer bits decide how large a value fits; the rest are fraction bits.
    range_mode "max": integer bits follow the largest value seen (WRAP).
    range_mode "learned": integer bits are trained like a weight, beginning
        at `start`, and larger values are clamped (saturate).
    """
    b = bits - 1 if signed else bits
    # (0,) = one range per feature; (0, 1) = one range for the whole tensor
    if place == "bias":
        axes = (0,)
    else:
        axes = (0,) if per_feature else (0, 1)
    if range_mode == "max":
        overflow, start = "WRAP", 2  # start hardly matters: the range follows the data
    else:
        overflow = "SAT" if place == "datalane" else "SAT_SYM"
    return QuantizerConfig("kbi", place, k0=signed, b0=b, i0=start,
                           bc=Constant(b), br=None, ic=None, ir=None,
                           round_mode="RND", overflow_mode=overflow,
                           homogeneous_axis=axes)


def build_quant_mlp(bits, seed, range_mode="max", input_range="feature", l1=1e-4):
    """Compiled MLP with inputs, weights, biases and activations at `bits` bits.

    range_mode: "max" sets each range from the largest training value;
        "learned" trains the ranges and clamps outliers. See _fixed_width.
    input_range: "feature" gives each of the 16 inputs its own integer bits,
        "layer" shares one setting. The total width is `bits` either way.

    The model outputs logits (scores before softmax), not quantized. Softmax
    is applied in the loss and in evaluate.py; it never changes which class
    wins, so accuracy is the same as with a softmax layer.
    """
    if bits < 2:
        raise ValueError("bits must be at least 2 (one sign bit + one value bit)")
    if range_mode not in ("max", "learned"):
        raise ValueError("range_mode must be 'max' or 'learned'")
    if input_range not in ("feature", "layer"):
        raise ValueError("input_range must be 'feature' or 'layer'")
    keras.utils.set_random_seed(seed)

    model = keras.Sequential(name=f"quant_mlp_{bits}bit")
    model.add(keras.Input(shape=(N_FEATURES,)))
    sizes = (*HIDDEN, N_CLASSES)
    for i, units in enumerate(sizes):
        first, last = i == 0, i == len(sizes) - 1
        # Learned weight ranges start at the size of the starting weights
        # (lecun_uniform limit); too wide a range would round them all to zero.
        fan_in = N_FEATURES if first else sizes[i - 1]
        w_start = math.ceil(math.log2(math.sqrt(3 / fan_in)))
        model.add(QDense(
            units,
            activation=None if last else "relu",
            kernel_initializer="lecun_uniform",
            kernel_regularizer=regularizers.l1(l1),
            # Each layer quantizes its own input, so this also quantizes the
            # previous layer's ReLU output (never negative: no sign bit).
            iq_conf=_fixed_width("datalane", bits, signed=first,
                                 per_feature=first and input_range == "feature",
                                 range_mode=range_mode),
            kq_conf=_fixed_width("weight", bits, signed=True,
                                 range_mode=range_mode, start=w_start),
            bq_conf=_fixed_width("bias", bits, signed=True,
                                 range_mode=range_mode, start=w_start),
            enable_oq=False,
            enable_ebops=False,  # no hardware-cost term in the loss
            name="output" if last else f"fc{i + 1}"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model


def set_integer_bits(model, X_train):
    """Fix the integer bits from the range of the TRAINING data.

    Call once after training and before evaluating or saving. Never pass test
    or drifted data: that would hide the overflow we want to measure.
    Does nothing to "learned" models, whose ranges were set by training.
    """
    trace_minmax(model, X_train, batch_size=4096)


def set_overflow(model, mode):
    """Choose what an already-trained model does with values that do not fit.

    "wrap": they wrap around to the other end of the range (like a car's
        odometer going from 999 to 000). "sat": they stop at the edge.
    Only the data quantizers change. Weights and biases are fixed numbers that
    drift cannot touch. The number formats and all weights stay the same.
    """
    if mode not in ("wrap", "sat"):
        raise ValueError("mode must be 'wrap' or 'sat'")
    for layer in model.layers:
        q = layer.iq.quantizer
        q._overflow_mode = mode.upper()
        q.stateless_quantizer = get_fixed_quantizer(q.round_mode, mode.upper())
    model.predict_function = None  # Keras caches the old behaviour otherwise


class DriftedBatches(keras.utils.PyDataset):
    """Feeds the network shuffled batches, each with its own random drift."""

    def __init__(self, X_raw, y, scaler, seed, batch_size):
        super().__init__()
        self.X_raw, self.y, self.scaler = X_raw, y, scaler
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(y))

    def __len__(self):
        return math.ceil(len(self.y) / self.batch_size)

    def __getitem__(self, i):
        rows = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        X = random_drift(self.X_raw.iloc[rows], self.rng, self.scaler.scale_)
        return scale(X, self.scaler), self.y[rows]

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.y))


def train_drift_aware(model, X_train_raw, y_train, scaler, seed, epochs=30,
                      batch_size=1024, verbose=2):
    """Same as train(), except that every batch is drifted a little.

    The same last 25% of the training set is held out. It gets drifted once,
    batch by batch, so early stopping also favours models that survive drift.
    """
    n_fit = int(len(y_train) * 0.75)
    batches = DriftedBatches(X_train_raw.iloc[:n_fit], y_train[:n_fit], scaler,
                             seed, batch_size)
    rng = np.random.default_rng(10_000 + seed)   # not the training stream
    X_val = np.concatenate([
        scale(random_drift(X_train_raw.iloc[i:i + batch_size], rng, scaler.scale_), scaler)
        for i in range(n_fit, len(y_train), batch_size)])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True)
    return model.fit(batches, epochs=epochs, validation_data=(X_val, y_train[n_fit:]),
                     callbacks=[stop], shuffle=False, verbose=verbose)
