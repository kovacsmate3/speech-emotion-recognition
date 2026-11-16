"""Scores used for both models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

METRICS = ("accuracy", "balanced_accuracy", "macro_f1")


def score(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample standard deviation (ddof=1) across folds, per metric."""
    rows = []
    for metric in METRICS:
        values = per_fold[metric].to_numpy(dtype=float)
        rows.append({
            "metric": metric,
            "mean": values.mean(),
            "std": values.std(ddof=1) if len(values) > 1 else np.nan,
            "n_folds": len(values),
        })
    return pd.DataFrame(rows)
