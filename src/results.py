"""Append one evaluation result to results/results.csv (the single source of truth).

Every evaluation in the project calls append_result() exactly once.
Columns: see COLUMNS below. Allowed values are checked in _check().
"""

import csv
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_PATH = REPO_ROOT / "results" / "results.csv"

COLUMNS = [
    "run_id", "timestamp", "phase", "model_kind", "bits", "seed", "backend",
    "overflow", "drift_kind", "drift_strength", "accuracy", "auc_macro", "n_test",
]

MODEL_KINDS = {"float", "quant", "quant_learned", "quant_driftaware"}
BACKENDS = {"keras", "hls4ml"}
OVERFLOWS = {"wrap", "sat"}
DRIFT_KINDS = {"none", "energy_scale", "pileup", "resolution"}


def _check(model_kind, bits, backend, overflow, drift_kind, drift_strength):
    if model_kind not in MODEL_KINDS:
        raise ValueError(f"model_kind must be one of {MODEL_KINDS}, got {model_kind!r}")
    if (model_kind == "float") != (bits is None):
        raise ValueError("bits must be None for float models and an int otherwise")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "keras" and overflow is not None:
        raise ValueError("overflow must be None for the keras backend")
    if backend == "hls4ml" and overflow not in OVERFLOWS:
        raise ValueError(f"overflow must be one of {OVERFLOWS} for hls4ml")
    if drift_kind not in DRIFT_KINDS:
        raise ValueError(f"drift_kind must be one of {DRIFT_KINDS}, got {drift_kind!r}")
    if drift_kind == "none" and drift_strength != 0:
        raise ValueError("drift_strength must be 0 when drift_kind is 'none'")


def append_result(*, phase, model_kind, seed, backend, accuracy, auc_macro, n_test,
                  bits=None, overflow=None, drift_kind="none", drift_strength=0.0,
                  path=DEFAULT_RESULTS_PATH):
    """Validate the fields, then append one row. Returns the row as a dict."""
    _check(model_kind, bits, backend, overflow, drift_kind, drift_strength)
    row = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": phase,
        "model_kind": model_kind,
        "bits": "" if bits is None else int(bits),
        "seed": int(seed),
        "backend": backend,
        "overflow": "" if overflow is None else overflow,
        "drift_kind": drift_kind,
        "drift_strength": float(drift_strength),
        "accuracy": float(accuracy),
        "auc_macro": float(auc_macro),
        "n_test": int(n_test),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return row
