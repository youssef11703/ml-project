"""Tests des fonctions d'aide MLflow (sans lancer MLflow)."""

import pandas as pd

from model_pipeline import (
    MLFLOW_METRIC_NAMES,
    build_pipeline,
    clean_and_engineer,
    evaluate_model,
    extract_hyperparameters,
    train_model,
)
from tests.test_model_pipeline import make_raw_frame


def test_extract_hyperparameters_keeps_only_simple_values():
    X = clean_and_engineer(make_raw_frame(n_rows=40))
    params = extract_hyperparameters(build_pipeline(X, "random_forest"))

    assert params["classifier__n_estimators"] == 500
    assert params["pca__n_components"] == 0.90
    assert all(key.startswith(("classifier__", "pca__")) for key in params)
    assert all(isinstance(v, (int, float, str, bool)) or v is None for v in params.values())


def test_metric_names_are_valid_for_mlflow():
    X = clean_and_engineer(make_raw_frame(n_rows=120, seed=5))
    y = pd.Series([0, 1] * 60)
    scores = evaluate_model(train_model(X, y, "decision_tree"), X, y, "dt", verbose=False)

    for key in MLFLOW_METRIC_NAMES:
        assert key in scores
    assert all(name.replace("_", "").isalnum() for name in MLFLOW_METRIC_NAMES.values())
