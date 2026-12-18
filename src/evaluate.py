"""Accuracy and macro AUC for a model on (possibly drifted) data."""

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score


def scores_from_probs(probs, y_true):
    """probs: (n, 5) class probabilities. y_true: integer labels.

    accuracy: fraction where the highest-probability class is right.
    auc_macro: one-vs-rest ROC AUC per class, averaged with equal weight.
    """
    probs = np.asarray(probs, dtype=np.float64)
    # float32 softmax rows can miss 1.0 by rounding; sklearn's AUC checks this
    probs = probs / probs.sum(axis=1, keepdims=True)
    acc = accuracy_score(y_true, probs.argmax(axis=1))
    auc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    return {"accuracy": float(acc), "auc_macro": float(auc), "n_test": int(len(y_true))}


def evaluate_keras(model, X_scaled, y_true, batch_size=4096):
    probs = model.predict(X_scaled, batch_size=batch_size, verbose=0)
    return scores_from_probs(probs, y_true)
