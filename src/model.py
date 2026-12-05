"""Model training, selection, persistence, and prediction utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    FEATURE_COLUMNS,
    MODEL_PATH,
    TARGET_COLUMN,
    prepare_features_df,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate MAE, MSE, RMSE, and R2 score from actual and predicted values."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset into reproducible training and testing sets."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_and_compare_models(df: pd.DataFrame) -> Dict[str, Any]:
    """Train Linear Regression and Random Forest Regressor and select the best model."""
    X_train, X_test, y_train, y_test = split_dataset(df)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}
    best_model_name = None
    best_r2 = -float("inf")
    best_model = None

    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        metrics = compute_regression_metrics(y_test.to_numpy(), y_pred)
        results[name] = {
            "model": estimator,
            "metrics": metrics,
            "y_test": y_test.to_numpy(),
            "y_pred": y_pred,
        }
        if metrics["R2"] > best_r2:
            best_r2 = metrics["R2"]
            best_model_name = name
            best_model = estimator

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "results": results,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def save_model(model: Any, model_path: Path = MODEL_PATH) -> Path:
    """Persist trained model to disk using Joblib."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load trained model from disk using Joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Please run 'python train_model.py' first."
        )
    try:
        model = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load trained model from '{path}': {exc}") from exc

    if not hasattr(model, "predict"):
        raise ValueError("Loaded object does not implement a valid 'predict' method.")
    return model


def predict_final_marks(model: Any, cleaned_data: Dict[str, Any]) -> float:
    """Predict final marks (clamped to [0, 100]) using the trained model."""
    if model is None:
        raise ValueError("Model is not loaded.")
    features_df = prepare_features_df(cleaned_data)
    try:
        raw_pred = model.predict(features_df)
        pred_value = float(np.asarray(raw_pred).ravel()[0])
    except Exception as exc:
        raise RuntimeError(f"Prediction failed: {exc}") from exc

    if np.isnan(pred_value) or np.isinf(pred_value):
        raise RuntimeError("Model returned an invalid non-finite prediction.")

    return round(float(np.clip(pred_value, 0.0, 100.0)), 2)


def classify_performance(predicted_marks: float) -> Tuple[str, str]:
    """Classify predicted marks into performance tier and badge color.

    - Excellent: 85-100
    - Good: 70-84
    - Average: 50-69
    - At Risk: Below 50
    """
    if predicted_marks >= 85.0:
        return "Excellent", "#16a34a"
    if predicted_marks >= 70.0:
        return "Good", "#2563eb"
    if predicted_marks >= 50.0:
        return "Average", "#d97706"
    return "At Risk", "#dc2626"
