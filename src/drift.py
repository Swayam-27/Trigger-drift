"""Make a drifted copy of the jets, imitating a detector that slowly changes.

Order matters: drift() works on RAW features, and the saved training scaler is
applied afterwards, because a real trigger keeps using its old scaler:

    X_drifted = drift(X_test_raw, "pileup", 5, rng)
    X_input = scale(X_drifted, scaler)      # same scaler as in training
"""

import numpy as np

from src.data import scale

MASS = "mass_mmdt"              # jet mass
MULTIPLICITY = "multiplicity"   # number of particles in the jet

# Every drift kind and the strengths we test (the table in CLAUDE.md)
STRENGTHS = {
    "energy_scale": [-0.10, -0.05, -0.02, 0.02, 0.05, 0.10],
    "pileup": [2, 5, 10],
    "resolution": [0.02, 0.05, 0.10],
}


def drift(X_raw, kind, strength, rng=None, *, train_std=None):
    """Return a drifted copy of X_raw. X_raw itself is never changed.

    X_raw: DataFrame of raw (unscaled) features.
    kind, strength: see STRENGTHS. Strength 0 returns the same values.
    rng: np.random.default_rng(seed). Only "resolution" is random and needs it.
    train_std: each feature's std on the TRAINING set, in column order
        (scaler.scale_). Only "resolution" needs it.
    """
    X = X_raw.copy()

    if kind == "energy_scale":
        # Only the mass moves: most other features are ratios of energies,
        # so a shift common to all energies cancels out of them.
        X[MASS] = X[MASS] * (1 + strength)

    elif kind == "pileup":
        X[MULTIPLICITY] = X[MULTIPLICITY] + strength

    elif kind == "resolution":
        if rng is None or train_std is None:
            raise ValueError("resolution drift needs rng and train_std")
        # One random number per jet and feature, scaled to that feature's size
        sigma = strength * np.asarray(train_std)
        noise = rng.normal(size=X.shape) * sigma
        X = X + noise.astype("float32")

    else:
        raise ValueError(f"Unknown drift kind {kind!r}; use one of {list(STRENGTHS)}")

    return X.astype(X_raw.dtypes)


def drifted_test_sets(X_raw, scaler, seed=0):
    """Yield (kind, strength, X_scaled) for clean data and then every drift.

    Every model sees exactly the same drifted jets, noise included, so any
    difference between models comes from the models.
    """
    yield "none", 0.0, scale(X_raw, scaler)
    for kind, strengths in STRENGTHS.items():
        for strength in strengths:
            rng = np.random.default_rng(seed)
            X = drift(X_raw, kind, strength, rng, train_std=scaler.scale_)
            yield kind, float(strength), scale(X, scaler)


def random_drift(X_raw, rng, train_std):
    """Apply one drift of a random kind and random strength (for training).

    Strengths are drawn anywhere inside the tested range, so the network sees
    many small drifts and some stronger ones, not just the tested values.
    """
    kind = rng.choice(list(STRENGTHS))
    if kind == "energy_scale":
        strength = rng.uniform(-0.10, 0.10)
    elif kind == "pileup":
        strength = rng.integers(0, 11)       # whole particles, 0 to 10
    else:
        strength = rng.uniform(0, 0.10)
    return drift(X_raw, kind, strength, rng, train_std=train_std)
