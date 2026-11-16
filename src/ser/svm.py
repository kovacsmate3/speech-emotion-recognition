"""SVM on eGeMAPS functionals, with the settings of the submitted notebook."""

from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SVM_PARAMS = {"C": 3.0, "kernel": "rbf", "gamma": "scale", "class_weight": "balanced"}


def build_svm(seed: int = 42) -> Pipeline:
    # The scaler sits inside the pipeline, so it is fitted on training actors only.
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(random_state=seed, **SVM_PARAMS)),
    ])
