"""Model evaluation, residual analysis, test case verification, and limitations."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.model import (
    classify_performance,
    compute_regression_metrics,
    predict_final_marks,
    split_dataset,
    train_and_compare_models,
)
from src.preprocessing import FEATURE_COLUMNS, validate_student_inputs
from src.recommendations import detect_academic_risk


def evaluate_saved_model_and_baseline(df: pd.DataFrame, saved_model: Any) -> Dict[str, Any]:
    """Evaluate the saved model and compare Linear Regression vs Random Forest on test data.

    All metrics are calculated dynamically from actual test set predictions.
    """
    comparison = train_and_compare_models(df)
    X_test = comparison["X_test"]
    y_test = comparison["y_test"].to_numpy()

    # Actual predictions from the loaded saved model on the test set
    saved_pred = np.clip(saved_model.predict(X_test), 0.0, 100.0)
    saved_metrics = compute_regression_metrics(y_test, saved_pred)
    residuals = y_test - saved_pred

    metrics_rows: List[Dict[str, Any]] = []
    for model_name, info in comparison["results"].items():
        row = {"Model": model_name}
        row.update(info["metrics"])
        metrics_rows.append(row)

    metrics_df = pd.DataFrame(metrics_rows)

    feature_importance_df = None
    if hasattr(saved_model, "feature_importances_"):
        feature_importance_df = (
            pd.DataFrame(
                {
                    "Feature": FEATURE_COLUMNS,
                    "Importance": saved_model.feature_importances_,
                }
            )
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
    elif hasattr(saved_model, "coef_"):
        feature_importance_df = (
            pd.DataFrame(
                {
                    "Feature": FEATURE_COLUMNS,
                    "Importance": np.abs(saved_model.coef_),
                }
            )
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )

    return {
        "saved_model_type": type(saved_model).__name__,
        "best_model_name": comparison["best_model_name"],
        "saved_metrics": saved_metrics,
        "metrics_df": metrics_df,
        "y_test": y_test,
        "y_pred": saved_pred,
        "residuals": residuals,
        "test_size": len(y_test),
        "train_size": len(comparison["X_train"]),
        "feature_importance_df": feature_importance_df,
    }


def run_evaluation_test_cases(model: Any) -> List[Dict[str, Any]]:
    """Run the 5 required test cases (normal, edge, and invalid inputs) through validation and prediction."""
    test_cases = [
        {
            "case_name": "1. Normal Student Input",
            "inputs": {
                "student_name": "Aarav Sharma",
                "study_hours": 5.0,
                "attendance": 85.0,
                "previous_marks": 76.0,
                "assignment_marks": 82.0,
                "internal_marks": 78.0,
                "extracurricular_hours": 1.5,
            },
            "expected_behavior": (
                "Passes validation cleanly and predicts a Good/Excellent score (~75-86) with Low Risk."
            ),
        },
        {
            "case_name": "2. Very Low Attendance Student",
            "inputs": {
                "student_name": "Rohan Verma",
                "study_hours": 3.5,
                "attendance": 38.0,
                "previous_marks": 65.0,
                "assignment_marks": 60.0,
                "internal_marks": 58.0,
                "extracurricular_hours": 2.0,
            },
            "expected_behavior": (
                "Predicts noticeably lower final marks due to poor attendance and flags Medium/High Risk citing low attendance."
            ),
        },
        {
            "case_name": "3. High Study Hours Student",
            "inputs": {
                "student_name": "Priya Nair",
                "study_hours": 9.5,
                "attendance": 94.0,
                "previous_marks": 88.0,
                "assignment_marks": 92.0,
                "internal_marks": 90.0,
                "extracurricular_hours": 1.0,
            },
            "expected_behavior": (
                "Predicts high marks (Excellent tier, >= 85) with diminishing returns above 7 study hours and Low Risk."
            ),
        },
        {
            "case_name": "4. Low Previous Marks Student",
            "inputs": {
                "student_name": "Karan Mehta",
                "study_hours": 2.0,
                "attendance": 62.0,
                "previous_marks": 32.0,
                "assignment_marks": 45.0,
                "internal_marks": 38.0,
                "extracurricular_hours": 3.5,
            },
            "expected_behavior": (
                "Predicts At Risk (< 50) or low Average score and triggers High Risk with actionable revision/attendance advice."
            ),
        },
        {
            "case_name": "5. Invalid or Missing Input",
            "inputs": {
                "student_name": "   ",
                "study_hours": -2.0,
                "attendance": 115.0,
                "previous_marks": 70.0,
                "assignment_marks": 75.0,
                "internal_marks": 70.0,
                "extracurricular_hours": 1.0,
            },
            "expected_behavior": (
                "Blocked by input validation before calling the model; returns clear error messages without crashing."
            ),
        },
    ]

    results: List[Dict[str, Any]] = []
    for case in test_cases:
        inp = case["inputs"]
        is_valid, errors, cleaned = validate_student_inputs(
            student_name=inp["student_name"],
            study_hours=inp["study_hours"],
            attendance=inp["attendance"],
            previous_marks=inp["previous_marks"],
            assignment_marks=inp["assignment_marks"],
            internal_marks=inp["internal_marks"],
            extracurricular_hours=inp["extracurricular_hours"],
        )

        if not is_valid:
            results.append(
                {
                    "case_name": case["case_name"],
                    "status": "Validation Blocked (Expected)",
                    "predicted_marks": "N/A",
                    "category": "N/A",
                    "risk_level": "N/A",
                    "expected_behavior": case["expected_behavior"],
                    "actual_output": "Errors caught: " + " | ".join(errors),
                }
            )
            continue

        pred = predict_final_marks(model, cleaned)
        category, _ = classify_performance(pred)
        risk_info = detect_academic_risk(
            study_hours=cleaned["study_hours"],
            attendance=cleaned["attendance"],
            previous_marks=cleaned["previous_marks"],
            predicted_marks=pred,
        )
        results.append(
            {
                "case_name": case["case_name"],
                "status": "Predicted Successfully",
                "predicted_marks": f"{pred:.2f} / 100",
                "category": category,
                "risk_level": risk_info["risk_level"],
                "expected_behavior": case["expected_behavior"],
                "actual_output": (
                    f"Predicted {pred:.2f}/100 ({category}), Risk: {risk_info['risk_level']}."
                ),
            }
        )

    return results


def get_model_limitations() -> List[Dict[str, str]]:
    """Return documented model limitations and failure cases."""
    return [
        {
            "title": "Synthetic Training Data Bias",
            "description": (
                "The model is trained on a synthetic dataset (data/student_data.csv) rather than real "
                "institutional records. Real-world student cohorts may exhibit different feature distributions "
                "and grading scales."
            ),
        },
        {
            "title": "Unmodeled External & Psychological Factors",
            "description": (
                "Factors such as exam anxiety, illness, family emergencies, teaching quality, or sudden "
                "changes in exam difficulty are not captured by the 6 numerical features, so predictions "
                "are estimates and never guaranteed."
            ),
        },
        {
            "title": "Out-of-Range & Tree Extrapolation Limits",
            "description": (
                "Tree-based models (like Random Forest) cannot extrapolate beyond the target range observed "
                "in training data, and extreme combinations (e.g., 0% attendance with 95 internal marks) "
                "are rare in training data and yield higher uncertainty."
            ),
        },
        {
            "title": "Study Quality vs. Study Quantity",
            "description": (
                "The model measures self-reported daily study hours, not study effectiveness. Passive reading "
                "for 8 hours/day may produce lower results than 4 hours/day of focused problem solving."
            ),
        },
    ]
