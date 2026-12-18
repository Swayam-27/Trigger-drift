"""Load the hls4ml jet dataset, split it, and fit the feature scaler.

Main entry point: prepare_data(). It returns RAW (unscaled) train/test
features plus the fitted scaler. Raw features are kept on purpose: later,
drift is applied to raw features and only then is the saved scaler applied.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCALER_PATH = REPO_ROOT / "models" / "scaler.joblib"

DATASET_NAME = "hls4ml_lhc_jets_hlf"
SPLIT_SEED = 42      # fixed seed for the 80/20 split; never change it
TEST_SIZE = 0.20
CLASSES = ["g", "q", "t", "w", "z"]  # label index i <-> CLASSES[i]


def load_raw():
    """Download (first time only; cached afterwards) and return (X, y).

    X: DataFrame of the 16 raw features. y: integer labels 0..4 (see CLASSES).
    """
    X, y = fetch_openml(DATASET_NAME, version=1, as_frame=True,
                        return_X_y=True, parser="auto")
    X = X.astype("float32")
    y = y.astype(str).map({c: i for i, c in enumerate(CLASSES)})
    if y.isna().any():
        raise ValueError(f"Unexpected labels: {sorted(set(y.unique()))}")
    return X, y.to_numpy(dtype=np.int64)


def prepare_data(n_rows=None, scaler_path=DEFAULT_SCALER_PATH, verbose=True):
    """Load, split 80/20 and fit a StandardScaler on the training part only.

    n_rows: if given, use only a random subset of this many jets (for quick
        code checks). None = the full dataset.
    scaler_path: where to save the fitted scaler. None = don't save (use this
        for quick checks so the real scaler isn't overwritten).

    Returns a dict with X_train_raw, X_test_raw (DataFrames), y_train,
    y_test (int arrays), scaler, feature_names.
    """
    X, y = load_raw()
    if verbose:
        print(f"Loaded {DATASET_NAME}: X {X.shape}, y {y.shape}")
        print("Columns:", list(X.columns))
        counts = np.bincount(y, minlength=len(CLASSES))
        print("Jets per class:", dict(zip(CLASSES, counts.tolist())))

    if n_rows is not None:
        idx = np.random.default_rng(SPLIT_SEED).choice(len(X), n_rows, replace=False)
        X, y = X.iloc[idx].reset_index(drop=True), y[idx]
        if verbose:
            print(f"Using a subset of {n_rows} jets")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)

    scaler = StandardScaler().fit(X_train.to_numpy())
    if scaler_path is not None:
        Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, scaler_path)
        if verbose:
            print(f"Saved scaler to {scaler_path}")

    if verbose:
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    return {
        "X_train_raw": X_train, "X_test_raw": X_test,
        "y_train": y_train, "y_test": y_test,
        "scaler": scaler, "feature_names": list(X.columns),
    }


def load_scaler(path=DEFAULT_SCALER_PATH):
    return joblib.load(path)


def scale(X_raw, scaler):
    """Apply an already-fitted scaler. Never refits."""
    X = X_raw.to_numpy() if isinstance(X_raw, pd.DataFrame) else np.asarray(X_raw)
    return scaler.transform(X).astype("float32")
