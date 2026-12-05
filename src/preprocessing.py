"""Data generation, loading, and input validation utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Project root and default artifact paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "student_data.csv"
MODEL_PATH = BASE_DIR / "models" / "student_model.pkl"
MODELS_DIR = BASE_DIR / "models"

FEATURE_COLUMNS: List[str] = [
    "study_hours",
    "attendance",
    "previous_marks",
    "assignment_marks",
    "internal_marks",
    "extracurricular_hours",
]
TARGET_COLUMN: str = "final_marks"

SUBJECT_NAMES: List[str] = [
    "Mathematics",
    "Programming",
    "Database Management",
    "Computer Networks",
    "Artificial Intelligence",
]


def generate_synthetic_dataset(
    num_records: int = 600,
    random_state: int = 42,
    save_path: Path = DATA_PATH,
) -> pd.DataFrame:
    """Generate a realistic synthetic student performance dataset and save to CSV.

    The dataset uses logical relationships between study habits, attendance,
    prior/internal assessments, extracurricular load, and final exam marks,
    with realistic Gaussian variation. It is strictly synthetic and not real
    student data.
    """
    if num_records < 500:
        raise ValueError("num_records must be at least 500.")

    rng = np.random.default_rng(random_state)

    # Latent student academic consistency factor to induce realistic correlations
    consistency = rng.normal(loc=0.0, scale=1.0, size=num_records)

    study_hours = np.clip(
        4.2 + 1.4 * consistency + rng.normal(0.0, 1.3, size=num_records),
        0.5,
        10.0,
    )
    attendance = np.clip(
        78.0 + 9.5 * consistency + rng.normal(0.0, 9.0, size=num_records),
        35.0,
        100.0,
    )
    previous_marks = np.clip(
        64.0 + 11.0 * consistency + 1.5 * study_hours + rng.normal(0.0, 7.5, size=num_records),
        22.0,
        98.0,
    )
    assignment_marks = np.clip(
        52.0 + 0.28 * attendance + 2.2 * study_hours + rng.normal(0.0, 6.5, size=num_records),
        25.0,
        100.0,
    )
    internal_marks = np.clip(
        0.48 * previous_marks + 0.25 * assignment_marks + 1.8 * study_hours + rng.normal(0.0, 6.0, size=num_records),
        20.0,
        100.0,
    )
    extracurricular_hours = np.clip(
        1.8 - 0.15 * consistency + rng.normal(0.0, 0.95, size=num_records),
        0.0,
        5.0,
    )

    # Logical target formula with diminishing returns on extreme study hours
    # and a mild penalty if extracurricular hours exceed 3 hrs/day.
    effective_study = np.where(
        study_hours <= 7.0,
        study_hours,
        7.0 + 0.45 * (study_hours - 7.0),
    )
    extracurricular_effect = np.where(
        extracurricular_hours <= 2.5,
        0.6 * extracurricular_hours,
        1.5 - 1.4 * (extracurricular_hours - 2.5),
    )

    raw_final = (
        6.0
        + 2.6 * effective_study
        + 0.18 * attendance
        + 0.26 * previous_marks
        + 0.18 * assignment_marks
        + 0.28 * internal_marks
        + extracurricular_effect
        + rng.normal(0.0, 2.8, size=num_records)
    )
    final_marks = np.clip(raw_final, 0.0, 100.0)

    df = pd.DataFrame(
        {
            "study_hours": np.round(study_hours, 2),
            "attendance": np.round(attendance, 2),
            "previous_marks": np.round(previous_marks, 2),
            "assignment_marks": np.round(assignment_marks, 2),
            "internal_marks": np.round(internal_marks, 2),
            "extracurricular_hours": np.round(extracurricular_hours, 2),
            "final_marks": np.round(final_marks, 2),
        }
    )

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    return df


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the student dataset from CSV."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Please run 'python train_model.py' first to generate the dataset."
        )

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read dataset from '{path}': {exc}") from exc

    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_cols)}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    df = df.dropna(subset=required_cols).reset_index(drop=True)
    if df.empty:
        raise ValueError("Dataset contains no valid rows after removing missing values.")

    return df


def _parse_finite_float(value: Any, field_label: str) -> Tuple[Optional[float], Optional[str]]:
    """Safely convert a value to a finite float."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None, f"{field_label} cannot be empty."
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None, f"{field_label} must be a valid number."
    if math.isnan(num) or math.isinf(num):
        return None, f"{field_label} must be a finite number."
    return num, None


def validate_student_inputs(
    student_name: Any,
    study_hours: Any,
    attendance: Any,
    previous_marks: Any,
    assignment_marks: Any,
    internal_marks: Any,
    extracurricular_hours: Any,
) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    """Validate all student prediction inputs and return cleaned values.

    Returns:
        (is_valid, error_messages, cleaned_dict)
    """
    errors: List[str] = []

    if student_name is None or not isinstance(student_name, str) or not student_name.strip():
        errors.append("Student name cannot be empty.")
        clean_name = ""
    else:
        clean_name = student_name.strip()

    parsed_study, err = _parse_finite_float(study_hours, "Study hours per day")
    if err:
        errors.append(err)
    elif parsed_study < 0 or parsed_study > 24:
        errors.append("Study hours per day must be between 0 and 24.")

    parsed_att, err = _parse_finite_float(attendance, "Attendance percentage")
    if err:
        errors.append(err)
    elif parsed_att < 0 or parsed_att > 100:
        errors.append("Attendance percentage must be between 0 and 100.")

    parsed_prev, err = _parse_finite_float(previous_marks, "Previous examination marks")
    if err:
        errors.append(err)
    elif parsed_prev < 0 or parsed_prev > 100:
        errors.append("Previous examination marks must be between 0 and 100.")

    parsed_assign, err = _parse_finite_float(assignment_marks, "Assignment marks")
    if err:
        errors.append(err)
    elif parsed_assign < 0 or parsed_assign > 100:
        errors.append("Assignment marks must be between 0 and 100.")

    parsed_internal, err = _parse_finite_float(internal_marks, "Internal examination marks")
    if err:
        errors.append(err)
    elif parsed_internal < 0 or parsed_internal > 100:
        errors.append("Internal examination marks must be between 0 and 100.")

    parsed_extra, err = _parse_finite_float(extracurricular_hours, "Extracurricular hours per day")
    if err:
        errors.append(err)
    elif parsed_extra < 0 or parsed_extra > 24:
        errors.append("Extracurricular hours per day must be between 0 and 24.")

    if (
        parsed_study is not None
        and parsed_extra is not None
        and 0 <= parsed_study <= 24
        and 0 <= parsed_extra <= 24
        and (parsed_study + parsed_extra) > 24
    ):
        errors.append("Combined study hours and extracurricular hours cannot exceed 24 hours per day.")

    if errors:
        return False, errors, None

    cleaned = {
        "student_name": clean_name,
        "study_hours": float(parsed_study),
        "attendance": float(parsed_att),
        "previous_marks": float(parsed_prev),
        "assignment_marks": float(parsed_assign),
        "internal_marks": float(parsed_internal),
        "extracurricular_hours": float(parsed_extra),
    }
    return True, [], cleaned


def validate_subject_marks(
    subject_marks: Dict[str, Any],
) -> Tuple[bool, List[str], Optional[Dict[str, float]]]:
    """Validate subject-wise marks (0 to 100)."""
    errors: List[str] = []
    cleaned: Dict[str, float] = {}

    if not subject_marks:
        return False, ["At least one subject mark is required."], None

    for subject, value in subject_marks.items():
        parsed, err = _parse_finite_float(value, f"{subject} marks")
        if err:
            errors.append(err)
        elif parsed < 0 or parsed > 100:
            errors.append(f"{subject} marks must be between 0 and 100.")
        else:
            cleaned[subject] = float(parsed)

    if errors:
        return False, errors, None
    return True, [], cleaned


def prepare_features_df(cleaned_data: Dict[str, Any]) -> pd.DataFrame:
    """Create a single-row DataFrame with exact model feature ordering."""
    row = {col: [float(cleaned_data[col])] for col in FEATURE_COLUMNS}
    return pd.DataFrame(row, columns=FEATURE_COLUMNS)
