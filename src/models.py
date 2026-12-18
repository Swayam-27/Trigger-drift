"""Model builders. For now only the float (unquantized) baseline MLP.

Architecture = the standard hls4ml jet-tagging benchmark:
16 inputs -> Dense 64 -> Dense 32 -> Dense 32 (ReLU) -> Dense 5 (softmax).
"""

import keras
from keras import layers, regularizers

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
